//! SparkInfer Stage B AOT attention, QK-norm/RoPE, SWA-commit, output-gate,
//! and BMS page-sealer program validation and binding for Muse-Glimmer-1.5-30B.
use crate::shared::{
    bms_kernels::{self, SealOwner, SealPrograms},
    memory::device::Device,
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::GqaRowServingLayout as Format;
use cuteafd_ffi::{
    programs::{Program, ProgramSpec, Programs, Scalar},
    CuteafdDeviceBuffer as Buffer, LIVE_ROWS_POINTER,
};
use cuteafd_loader_muse_glimmer::families::muse_glimmer::{
    attention_scratch_bytes, AttentionProgramNames, Config, KvLayout, MuseKvFormats,
    DECODE_MAX_SPLITS, DECODE_SPLIT_CHUNK, HEAD_DIM, SWA_DECODE_MAX_SPLITS,
};
use std::{collections::BTreeSet, ffi::c_void};

const ATTN_GATE_POINTERS: &[&str] = &["attn", "gate", "out"];
const QK_BASE_POINTERS: &[&str] = &[
    "q_raw",
    "k_raw",
    "v",
    "positions",
    "cos",
    "sin",
    "kv_slots",
    "q",
    "kv_dst",
];
const FULL_ATTN_BASE_POINTERS: &[&str] = &[
    "q",
    "kv_cache",
    "positions",
    "page_table",
    "out",
    "scratch",
];
const SWA_ATTN_POINTERS: &[&str] = &[
    "q",
    "kv_step",
    "ring",
    "positions",
    "ring_slots",
    "seq_first",
    "out",
    "scratch",
];
const SWA_COMMIT_POINTERS: &[&str] = &["kv_step", "ring", "ring_slots", "seq_first"];

fn is_rht(format: Format) -> bool {
    matches!(format, Format::I4mr | Format::I8I4mr)
}

fn rotates_k(format: Format) -> bool {
    matches!(format, Format::I4mr)
}

pub(super) fn qk_full_pointers(format: Format) -> Vec<&'static str> {
    let mut ptrs = QK_BASE_POINTERS.to_vec();
    if format.bms_layout().is_some() {
        ptrs.extend_from_slice(bms_kernels::WRITER_POINTERS);
        if rotates_k(format) {
            ptrs.push("k_signs");
        }
        if is_rht(format) {
            ptrs.push("v_signs");
        }
    }
    ptrs
}

pub(super) fn full_attention_pointers(format: Format) -> Vec<&'static str> {
    let mut ptrs = FULL_ATTN_BASE_POINTERS.to_vec();
    if is_rht(format) {
        ptrs.push("v_signs");
    }
    ptrs
}

fn with_live_ptr(base: &[&'static str]) -> Vec<&'static str> {
    let mut out = base.to_vec();
    out.push(LIVE_ROWS_POINTER);
    out
}

/// Filter selecting ONLY this rank's active Muse-Glimmer Stage B attention,
/// QK-norm/RoPE, SWA-commit, output-gate, BMS-sealer, and optional `*_live`
/// twin programs for pre-weight CUDA module loading.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct AttentionProgramFilter {
    names: BTreeSet<String>,
}

impl AttentionProgramFilter {
    pub(super) fn for_rank(
        world: usize,
        formats: MuseKvFormats,
        ring_rows: u64,
        include_live: bool,
    ) -> Result<Self> {
        let required = AttentionProgramNames::for_config(world, formats, ring_rows)?;
        let mut names = BTreeSet::new();
        for name in required.exact_names() {
            names.insert(name.to_owned());
        }
        if include_live {
            for name in required.live_names() {
                names.insert(name);
            }
        }
        Ok(Self { names })
    }

    pub(super) fn matches(&self, name: &str) -> bool {
        self.names.contains(name)
    }
}

/// Validate a rank's required exact (and optional `*_live`) Muse-Glimmer Stage B
/// `ProgramSpec`s without requiring a CUDA context. Returns the list of missing
/// `*_live` twins so callers can pass it directly to `LiveDecodeRequirements`.
pub(super) fn validate_rank_specs<'s>(
    cfg: &Config,
    world: usize,
    kv: &KvLayout,
    formats: MuseKvFormats,
    decode_rows: usize,
    prefill_rows: usize,
    spec_of: impl Fn(&str) -> Result<&'s ProgramSpec>,
    spec_opt: impl Fn(&str) -> Result<Option<&'s ProgramSpec>>,
) -> Result<Vec<String>> {
    ensure!(
        matches!(world, 1 | 2)
            && cfg.head_dim == HEAD_DIM
            && cfg.num_attention_heads == 32
            && cfg.num_key_value_heads == 2,
        "invalid Muse-Glimmer attention geometry"
    );
    let heads = cfg.num_attention_heads / world;
    let kv_heads = cfg.num_key_value_heads / world;
    let names = AttentionProgramNames::for_config(world, formats, kv.ring.rows)?;
    let full_bms = formats.full.bms_layout();

    let check_abi = |name: &str,
                     spec: &ProgramSpec,
                     ptrs: &[&str],
                     scalars: &[u8]|
     -> Result<()> {
        ensure!(
            spec.pointers.iter().map(String::as_str).eq(ptrs.iter().copied()),
            "{name}: pointers {:?} differ from expected {ptrs:?}",
            spec.pointers
        );
        ensure!(
            spec.scalar_kinds == scalars,
            "{name}: scalar kinds {:?} differ from expected {:?}",
            String::from_utf8_lossy(&spec.scalar_kinds),
            String::from_utf8_lossy(scalars)
        );
        Ok(())
    };

    // 1. attn_gate
    let gate_spec = spec_of(&names.attn_gate)?;
    check_abi(&names.attn_gate, gate_spec, ATTN_GATE_POINTERS, b"i")?;
    ensure!(
        gate_spec.geometry["heads"] == heads
            && gate_spec.geometry["head_dim"] == HEAD_DIM
            && gate_spec.geometry["width"] == heads * HEAD_DIM,
        "{}: attn_gate geometry mismatch: {}",
        names.attn_gate,
        gate_spec.geometry
    );

    // 2. qk_norm_nope_full
    let qk_full_ptrs = qk_full_pointers(formats.full);
    let qk_full_scalars: &[u8] = if full_bms.is_some() { b"ill" } else { b"i" };
    let qk_full_spec = spec_of(&names.qk_norm_nope_full)?;
    check_abi(
        &names.qk_norm_nope_full,
        qk_full_spec,
        &qk_full_ptrs,
        qk_full_scalars,
    )?;
    ensure!(
        qk_full_spec.geometry["heads"] == heads
            && qk_full_spec.geometry["kv_heads"] == kv_heads
            && qk_full_spec.geometry["head_dim"] == HEAD_DIM
            && qk_full_spec.geometry["kind"] == "full"
            && qk_full_spec.geometry["kv_cache"] == formats.full.label()
            && qk_full_spec.geometry["record_bytes"] == kv.record_bytes
            && (full_bms.is_none() || qk_full_spec.geometry["page_stride_bytes"] == kv.page_bytes),
        "{}: qk_norm_nope_full geometry mismatch: {}",
        names.qk_norm_nope_full,
        qk_full_spec.geometry
    );

    // 3. qk_norm_rope_swa
    let qk_swa_spec = spec_of(&names.qk_norm_rope_swa)?;
    check_abi(&names.qk_norm_rope_swa, qk_swa_spec, QK_BASE_POINTERS, b"i")?;
    ensure!(
        qk_swa_spec.geometry["heads"] == heads
            && qk_swa_spec.geometry["kv_heads"] == kv_heads
            && qk_swa_spec.geometry["head_dim"] == HEAD_DIM
            && qk_swa_spec.geometry["kind"] == "swa"
            && qk_swa_spec.geometry["kv_cache"] == formats.sliding.label()
            && qk_swa_spec.geometry["record_bytes"] == kv.sliding_record_bytes,
        "{}: qk_norm_rope_swa geometry mismatch: {}",
        names.qk_norm_rope_swa,
        qk_swa_spec.geometry
    );

    // 4. attention_full_prefill
    let full_ptrs = full_attention_pointers(formats.full);
    let full_pre_spec = spec_of(&names.attention_full_prefill)?;
    check_abi(&names.attention_full_prefill, full_pre_spec, &full_ptrs, b"ii")?;
    ensure!(
        full_pre_spec.capacity_rows as usize >= prefill_rows
            && full_pre_spec.geometry["heads"] == heads
            && full_pre_spec.geometry["kv_heads"] == kv_heads
            && full_pre_spec.geometry["head_dim"] == HEAD_DIM
            && full_pre_spec.geometry["kind"] == "full"
            && full_pre_spec.geometry["route"] == "prefill"
            && full_pre_spec.geometry["kv_cache"] == formats.full.label()
            && full_pre_spec.geometry["max_splits"] == 1
            && full_pre_spec.geometry["record_bytes"] == kv.record_bytes
            && (full_bms.is_none() || full_pre_spec.geometry["page_stride_bytes"] == kv.page_bytes)
            && (!is_rht(formats.full) || full_pre_spec.geometry["inverse_fused"] == true)
            && full_pre_spec.scratch.get("scratch").copied() == Some(1024),
        "{}: attention_full_prefill contract mismatch (cap={}, scratch={:?}, geom={})",
        names.attention_full_prefill,
        full_pre_spec.capacity_rows,
        full_pre_spec.scratch,
        full_pre_spec.geometry
    );

    // 5. attention_full_decode
    let full_dec_spec = spec_of(&names.attention_full_decode)?;
    check_abi(&names.attention_full_decode, full_dec_spec, &full_ptrs, b"iii")?;
    let expected_full_scratch = attention_scratch_bytes(
        heads,
        full_dec_spec.capacity_rows as usize,
        DECODE_MAX_SPLITS,
    )? as u64;
    ensure!(
        full_dec_spec.capacity_rows as usize >= decode_rows
            && full_dec_spec.geometry["heads"] == heads
            && full_dec_spec.geometry["kv_heads"] == kv_heads
            && full_dec_spec.geometry["head_dim"] == HEAD_DIM
            && full_dec_spec.geometry["kind"] == "full"
            && full_dec_spec.geometry["route"] == "decode"
            && full_dec_spec.geometry["kv_cache"] == formats.full.label()
            && full_dec_spec.geometry["max_splits"] == DECODE_MAX_SPLITS
            && full_dec_spec.geometry["split_chunk"] == DECODE_SPLIT_CHUNK
            && full_dec_spec.geometry["per_row_splits"] == true
            && full_dec_spec.geometry["record_bytes"] == kv.record_bytes
            && (full_bms.is_none() || full_dec_spec.geometry["page_stride_bytes"] == kv.page_bytes)
            && (!is_rht(formats.full) || full_dec_spec.geometry["inverse_fused"] == true)
            && full_dec_spec.scratch.get("scratch").copied() == Some(expected_full_scratch),
        "{}: attention_full_decode contract mismatch (cap={}, expected_scratch={}, scratch={:?}, geom={})",
        names.attention_full_decode,
        full_dec_spec.capacity_rows,
        expected_full_scratch,
        full_dec_spec.scratch,
        full_dec_spec.geometry
    );

    // 6. attention_swa_prefill
    let swa_pre_spec = spec_of(&names.attention_swa_prefill)?;
    check_abi(&names.attention_swa_prefill, swa_pre_spec, SWA_ATTN_POINTERS, b"i")?;
    ensure!(
        swa_pre_spec.capacity_rows as usize >= prefill_rows
            && swa_pre_spec.geometry["heads"] == heads
            && swa_pre_spec.geometry["kv_heads"] == kv_heads
            && swa_pre_spec.geometry["head_dim"] == HEAD_DIM
            && swa_pre_spec.geometry["kind"] == "swa"
            && swa_pre_spec.geometry["route"] == "prefill"
            && swa_pre_spec.geometry["ring_rows"] == kv.ring.rows
            && swa_pre_spec.geometry["window"] == cfg.sliding_window
            && swa_pre_spec.geometry["kv_cache"] == formats.sliding.label()
            && swa_pre_spec.geometry["max_splits"] == 1
            && swa_pre_spec.geometry["record_bytes"] == kv.sliding_record_bytes
            && swa_pre_spec.scratch.get("scratch").copied() == Some(1024),
        "{}: attention_swa_prefill contract mismatch (cap={}, scratch={:?}, geom={})",
        names.attention_swa_prefill,
        swa_pre_spec.capacity_rows,
        swa_pre_spec.scratch,
        swa_pre_spec.geometry
    );

    // 7. attention_swa_decode
    let swa_dec_spec = spec_of(&names.attention_swa_decode)?;
    check_abi(&names.attention_swa_decode, swa_dec_spec, SWA_ATTN_POINTERS, b"i")?;
    let expected_swa_scratch = attention_scratch_bytes(
        heads,
        swa_dec_spec.capacity_rows as usize,
        SWA_DECODE_MAX_SPLITS,
    )? as u64;
    ensure!(
        swa_dec_spec.capacity_rows as usize >= decode_rows
            && swa_dec_spec.geometry["heads"] == heads
            && swa_dec_spec.geometry["kv_heads"] == kv_heads
            && swa_dec_spec.geometry["head_dim"] == HEAD_DIM
            && swa_dec_spec.geometry["kind"] == "swa"
            && swa_dec_spec.geometry["route"] == "decode"
            && swa_dec_spec.geometry["ring_rows"] == kv.ring.rows
            && swa_dec_spec.geometry["window"] == cfg.sliding_window
            && swa_dec_spec.geometry["kv_cache"] == formats.sliding.label()
            && swa_dec_spec.geometry["max_splits"] == SWA_DECODE_MAX_SPLITS
            && swa_dec_spec.geometry["split_chunk"] == DECODE_SPLIT_CHUNK
            && swa_dec_spec.geometry["per_row_splits"] == true
            && swa_dec_spec.geometry["record_bytes"] == kv.sliding_record_bytes
            && swa_dec_spec.scratch.get("scratch").copied() == Some(expected_swa_scratch),
        "{}: attention_swa_decode contract mismatch (cap={}, expected_scratch={}, scratch={:?}, geom={})",
        names.attention_swa_decode,
        swa_dec_spec.capacity_rows,
        expected_swa_scratch,
        swa_dec_spec.scratch,
        swa_dec_spec.geometry
    );

    // 8. swa_commit
    let commit_spec = spec_of(&names.swa_commit)?;
    check_abi(&names.swa_commit, commit_spec, SWA_COMMIT_POINTERS, b"i")?;
    ensure!(
        commit_spec.capacity_rows as usize >= prefill_rows
            && commit_spec.geometry["heads"] == heads
            && commit_spec.geometry["kv_heads"] == kv_heads
            && commit_spec.geometry["head_dim"] == HEAD_DIM
            && commit_spec.geometry["ring_rows"] == kv.ring.rows
            && commit_spec.geometry["kv_cache"] == formats.sliding.label()
            && commit_spec.geometry["record_bytes"] == kv.sliding_record_bytes,
        "{}: swa_commit contract mismatch (cap={}, geom={})",
        names.swa_commit,
        commit_spec.capacity_rows,
        commit_spec.geometry
    );

    // 9. BMS page sealers (if BMS full KV format)
    if let Some(layout) = full_bms {
        let owner = SealOwner::Rows {
            layout,
            kv_heads,
            k_dim: HEAD_DIM,
            v_dim: HEAD_DIM,
        };
        let seal_name = names.bms_seal.as_deref().context("missing BMS seal name")?;
        let seal_from_name = names
            .bms_seal_from
            .as_deref()
            .context("missing BMS seal_from name")?;
        bms_kernels::validate_seal_spec(seal_name, false, owner, spec_of(seal_name)?)?;
        bms_kernels::validate_seal_spec(seal_from_name, true, owner, spec_of(seal_from_name)?)?;
    }

    // 10. Optional `*_live` decode twins
    let mut missing_live = Vec::new();
    for base in names.live_base_names() {
        let exact = spec_of(base)?;
        let live_name = cuteafd_ffi::live_program_name(base);
        match spec_opt(&live_name)? {
            Some(twin) => cuteafd_ffi::validate_live_twin(exact, twin, &[])?,
            None => missing_live.push(live_name),
        }
    }
    Ok(missing_live)
}

struct LiveTwins<'a> {
    attn_gate: Program<'a>,
    qk_norm_nope_full: Program<'a>,
    qk_norm_rope_swa: Program<'a>,
    attention_full_decode: Program<'a>,
    attention_swa_decode: Program<'a>,
    swa_commit: Program<'a>,
}

/// Bound SparkInfer Stage B attention & BMS programs for one Muse-Glimmer rank.
pub(super) struct AttentionPrograms<'a> {
    attn_gate: Program<'a>,
    qk_norm_nope_full: Program<'a>,
    qk_norm_rope_swa: Program<'a>,
    attention_full_prefill: Program<'a>,
    attention_full_decode: Program<'a>,
    attention_swa_prefill: Program<'a>,
    attention_swa_decode: Program<'a>,
    swa_commit: Program<'a>,
    live: Option<LiveTwins<'a>>,
    missing_live: Vec<String>,
    pub(super) bms_seals: Option<SealPrograms<'a>>,
}

impl<'a> AttentionPrograms<'a> {
    pub(super) fn bind(
        device: Device<'a>,
        programs: &'a Programs<'a>,
        cfg: &Config,
        world: usize,
        kv: &KvLayout,
        formats: MuseKvFormats,
        decode_rows: usize,
        prefill_rows: usize,
    ) -> Result<Self> {
        let missing_live = validate_rank_specs(
            cfg,
            world,
            kv,
            formats,
            decode_rows,
            prefill_rows,
            |name| programs.spec(name),
            |name| programs.spec_optional(name),
        )?;
        let names = AttentionProgramNames::for_config(world, formats, kv.ring.rows)?;
        let qk_full_ptrs = qk_full_pointers(formats.full);
        let full_ptrs = full_attention_pointers(formats.full);
        let bms_seals = match formats.full.bms_layout() {
            Some(layout) => {
                let owner = SealOwner::Rows {
                    layout,
                    kv_heads: cfg.num_key_value_heads / world,
                    k_dim: HEAD_DIM,
                    v_dim: HEAD_DIM,
                };
                Some(bms_kernels::bind_seals(
                    device,
                    programs,
                    names.prefix,
                    layout.program_suffix(),
                    owner,
                )?)
            }
            None => None,
        };
        device.run(|| {
            let attn_gate = programs.program(&names.attn_gate, ATTN_GATE_POINTERS)?;
            let qk_norm_nope_full = programs.program(&names.qk_norm_nope_full, &qk_full_ptrs)?;
            let qk_norm_rope_swa = programs.program(&names.qk_norm_rope_swa, QK_BASE_POINTERS)?;
            let attention_full_prefill =
                programs.program(&names.attention_full_prefill, &full_ptrs)?;
            let attention_full_decode =
                programs.program(&names.attention_full_decode, &full_ptrs)?;
            let attention_swa_prefill =
                programs.program(&names.attention_swa_prefill, SWA_ATTN_POINTERS)?;
            let attention_swa_decode =
                programs.program(&names.attention_swa_decode, SWA_ATTN_POINTERS)?;
            let swa_commit = programs.program(&names.swa_commit, SWA_COMMIT_POINTERS)?;
            let live = if missing_live.is_empty() {
                Some(LiveTwins {
                    attn_gate: programs.program(
                        &cuteafd_ffi::live_program_name(&names.attn_gate),
                        &with_live_ptr(ATTN_GATE_POINTERS),
                    )?,
                    qk_norm_nope_full: programs.program(
                        &cuteafd_ffi::live_program_name(&names.qk_norm_nope_full),
                        &with_live_ptr(&qk_full_ptrs),
                    )?,
                    qk_norm_rope_swa: programs.program(
                        &cuteafd_ffi::live_program_name(&names.qk_norm_rope_swa),
                        &with_live_ptr(QK_BASE_POINTERS),
                    )?,
                    attention_full_decode: programs.program(
                        &cuteafd_ffi::live_program_name(&names.attention_full_decode),
                        &with_live_ptr(&full_ptrs),
                    )?,
                    attention_swa_decode: programs.program(
                        &cuteafd_ffi::live_program_name(&names.attention_swa_decode),
                        &with_live_ptr(SWA_ATTN_POINTERS),
                    )?,
                    swa_commit: programs.program(
                        &cuteafd_ffi::live_program_name(&names.swa_commit),
                        &with_live_ptr(SWA_COMMIT_POINTERS),
                    )?,
                })
            } else {
                None
            };
            Ok(Self {
                attn_gate,
                qk_norm_nope_full,
                qk_norm_rope_swa,
                attention_full_prefill,
                attention_full_decode,
                attention_swa_prefill,
                attention_swa_decode,
                swa_commit,
                live,
                missing_live,
                bms_seals,
            })
        })
    }

    pub(super) fn missing_live(&self) -> &[String] {
        &self.missing_live
    }

    /// Launch exact program or its `*_live` twin (when `live_rows_ptr` is `Some`).
    /// Refuses exact-row fallback when `live_rows_ptr` is `Some` and twins are absent.
    unsafe fn dispatch(
        exact: &Program<'a>,
        twin: Option<&Program<'a>>,
        buffers: &[Buffer],
        scalars: &[Scalar],
        live_rows_ptr: Option<*mut c_void>,
        stream: *mut c_void,
    ) -> Result<()> {
        let mut ptrs: Vec<*mut c_void> = buffers.iter().map(|b| b.ptr).collect();
        if let Some(live_ptr) = live_rows_ptr {
            let prog = twin.context(
                "bucketed Muse-Glimmer graph requires *_live attention program (refusing exact-row fallback)",
            )?;
            ptrs.push(live_ptr);
            // SAFETY: caller guarantees live device operands and live_rows_ptr valid through stream retirement.
            unsafe { prog.launch(&ptrs, scalars, stream) }
        } else {
            // SAFETY: caller guarantees live device operands valid through stream retirement.
            unsafe { exact.launch(&ptrs, scalars, stream) }
        }
    }

    pub(super) unsafe fn launch_attn_gate(
        &self,
        buffers: &[Buffer],
        rows: i32,
        live_rows_ptr: Option<*mut c_void>,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            Self::dispatch(
                &self.attn_gate,
                self.live.as_ref().map(|l| &l.attn_gate),
                buffers,
                &[Scalar::I32(rows)],
                live_rows_ptr,
                stream,
            )
        }
    }

    pub(super) unsafe fn launch_qk_norm_nope_full(
        &self,
        buffers: &[Buffer],
        scalars: &[Scalar],
        live_rows_ptr: Option<*mut c_void>,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            Self::dispatch(
                &self.qk_norm_nope_full,
                self.live.as_ref().map(|l| &l.qk_norm_nope_full),
                buffers,
                scalars,
                live_rows_ptr,
                stream,
            )
        }
    }

    pub(super) unsafe fn launch_qk_norm_rope_swa(
        &self,
        buffers: &[Buffer],
        rows: i32,
        live_rows_ptr: Option<*mut c_void>,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            Self::dispatch(
                &self.qk_norm_rope_swa,
                self.live.as_ref().map(|l| &l.qk_norm_rope_swa),
                buffers,
                &[Scalar::I32(rows)],
                live_rows_ptr,
                stream,
            )
        }
    }

    pub(super) unsafe fn launch_attention_full_prefill(
        &self,
        buffers: &[Buffer],
        rows: i32,
        table_stride: i32,
        stream: *mut c_void,
    ) -> Result<()> {
        let ptrs: Vec<*mut c_void> = buffers.iter().map(|b| b.ptr).collect();
        // SAFETY: caller guarantees live device operands through stream retirement.
        unsafe {
            self.attention_full_prefill
                .launch(&ptrs, &[Scalar::I32(rows), Scalar::I32(table_stride)], stream)
        }
    }

    pub(super) unsafe fn launch_attention_full_decode(
        &self,
        buffers: &[Buffer],
        rows: i32,
        table_stride: i32,
        live_rows_ptr: Option<*mut c_void>,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            Self::dispatch(
                &self.attention_full_decode,
                self.live.as_ref().map(|l| &l.attention_full_decode),
                buffers,
                &[
                    Scalar::I32(rows),
                    Scalar::I32(table_stride),
                    Scalar::I32(DECODE_MAX_SPLITS as i32),
                ],
                live_rows_ptr,
                stream,
            )
        }
    }

    pub(super) unsafe fn launch_attention_swa_prefill(
        &self,
        buffers: &[Buffer],
        rows: i32,
        stream: *mut c_void,
    ) -> Result<()> {
        let ptrs: Vec<*mut c_void> = buffers.iter().map(|b| b.ptr).collect();
        // SAFETY: caller guarantees live device operands through stream retirement.
        unsafe {
            self.attention_swa_prefill
                .launch(&ptrs, &[Scalar::I32(rows)], stream)
        }
    }

    pub(super) unsafe fn launch_attention_swa_decode(
        &self,
        buffers: &[Buffer],
        rows: i32,
        live_rows_ptr: Option<*mut c_void>,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            Self::dispatch(
                &self.attention_swa_decode,
                self.live.as_ref().map(|l| &l.attention_swa_decode),
                buffers,
                &[Scalar::I32(rows)],
                live_rows_ptr,
                stream,
            )
        }
    }

    pub(super) unsafe fn launch_swa_commit(
        &self,
        buffers: &[Buffer],
        rows: i32,
        live_rows_ptr: Option<*mut c_void>,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            Self::dispatch(
                &self.swa_commit,
                self.live.as_ref().map(|l| &l.swa_commit),
                buffers,
                &[Scalar::I32(rows)],
                live_rows_ptr,
                stream,
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_core::{GqaRowServingLayout as Fmt, KV_BMS_BLOCK_ROWS, KV_BMS_PAGE_VERSION};
    use serde_json::json;
    use std::collections::HashMap;

    fn cfg() -> Config {
        Config::parse(&serde_json::from_str(include_str!(
            "../../../../cuteafd-loader-muse-glimmer/tests/4bc2b405-config.json"
        ))
        .unwrap())
        .unwrap()
    }

    fn parse_manifest_specs(raw: &serde_json::Value) -> Result<HashMap<String, ProgramSpec>> {
        let mut out = HashMap::new();
        for entry in raw["programs"]
            .as_array()
            .context("manifest missing programs array")?
        {
            let name = entry["name"].as_str().context("program missing name")?.to_owned();
            let pointers: Vec<String> = entry["pointers"]
                .as_array()
                .context("program missing pointers")?
                .iter()
                .map(|p| Ok(p["name"].as_str().context("pointer missing name")?.to_owned()))
                .collect::<Result<_>>()?;
            let scalar_kinds: Vec<u8> = entry["scalars"]
                .as_array()
                .context("program missing scalars")?
                .iter()
                .map(|s| match s["type"].as_str().unwrap_or("") {
                    "int32" => Ok(b'i'),
                    "int64" => Ok(b'l'),
                    "float32" => Ok(b'f'),
                    other => anyhow::bail!("unknown scalar type {other}"),
                })
                .collect::<Result<_>>()?;
            let mut scratch = HashMap::new();
            if let Some(map) = entry["scratch_bytes_at_capacity"].as_object() {
                for (k, v) in map {
                    scratch.insert(k.clone(), v.as_u64().context("scratch not u64")?);
                }
            }
            let capacity_rows = entry["capacity_rows"].as_u64().unwrap_or(0) as u32;
            out.insert(
                name.clone(),
                ProgramSpec {
                    name,
                    pointers,
                    scalar_kinds,
                    scratch,
                    capacity_rows,
                    geometry: entry["geometry"].clone(),
                },
            );
        }
        Ok(out)
    }

    fn make_spec(
        name: &str,
        ptrs: &[&str],
        scalars: &[u8],
        cap: u32,
        scratch: &[(&str, u64)],
        geometry: serde_json::Value,
    ) -> ProgramSpec {
        ProgramSpec {
            name: name.to_owned(),
            pointers: ptrs.iter().map(|s| (*s).to_owned()).collect(),
            scalar_kinds: scalars.to_vec(),
            scratch: scratch.iter().map(|&(k, v)| (k.to_owned(), v)).collect(),
            capacity_rows: cap,
            geometry,
        }
    }

    fn synthetic_specs(
        c: &Config,
        world: usize,
        formats: MuseKvFormats,
        decode_rows: usize,
        include_live: bool,
    ) -> Result<HashMap<String, ProgramSpec>> {
        let kv = KvLayout::new(c, world, formats, decode_rows as u64)?;
        let names = AttentionProgramNames::for_config(world, formats, kv.ring.rows)?;
        let heads = 32 / world;
        let kv_heads = 2 / world;
        let qk_full_ptrs = qk_full_pointers(formats.full);
        let full_ptrs = full_attention_pointers(formats.full);
        let qk_full_scalars: &[u8] = if formats.full.bms_layout().is_some() {
            b"ill"
        } else {
            b"i"
        };
        let mut specs = HashMap::new();
        let mut add = |s: ProgramSpec, with_live: bool| {
            if with_live && include_live {
                let mut live = s.clone();
                live.name = cuteafd_ffi::live_program_name(&s.name);
                live.pointers.push(LIVE_ROWS_POINTER.to_owned());
                live.geometry["live_rows"] = json!(true);
                specs.insert(live.name.clone(), live);
            }
            specs.insert(s.name.clone(), s);
        };
        add(
            make_spec(
                &names.attn_gate,
                ATTN_GATE_POINTERS,
                b"i",
                4096,
                &[],
                json!({"heads": heads, "head_dim": 128, "width": heads * 128}),
            ),
            true,
        );
        let full_bms_present = formats.full.bms_layout().is_some();
        let mut qk_full_geom = json!({
            "heads": heads, "kv_heads": kv_heads, "head_dim": 128, "kind": "full",
            "kv_cache": formats.full.label(), "record_bytes": kv.record_bytes
        });
        if full_bms_present {
            qk_full_geom["page_stride_bytes"] = json!(kv.page_bytes);
        }
        add(
            make_spec(
                &names.qk_norm_nope_full,
                &qk_full_ptrs,
                qk_full_scalars,
                4096,
                &[],
                qk_full_geom,
            ),
            true,
        );
        add(
            make_spec(
                &names.qk_norm_rope_swa,
                QK_BASE_POINTERS,
                b"i",
                4096,
                &[],
                json!({
                    "heads": heads, "kv_heads": kv_heads, "head_dim": 128, "kind": "swa",
                    "kv_cache": formats.sliding.label(), "record_bytes": kv.sliding_record_bytes
                }),
            ),
            true,
        );
        let rht = is_rht(formats.full);
        let mut full_pre_geom = json!({
            "heads": heads, "kv_heads": kv_heads, "head_dim": 128, "kind": "full",
            "route": "prefill", "kv_cache": formats.full.label(), "max_splits": 1,
            "split_chunk": 0, "record_bytes": kv.record_bytes
        });
        if full_bms_present {
            full_pre_geom["page_stride_bytes"] = json!(kv.page_bytes);
        }
        if rht {
            full_pre_geom["inverse_fused"] = json!(true);
        }
        add(
            make_spec(
                &names.attention_full_prefill,
                &full_ptrs,
                b"ii",
                4096,
                &[("scratch", 1024)],
                full_pre_geom,
            ),
            false,
        );
        let full_scratch = attention_scratch_bytes(heads, 128, DECODE_MAX_SPLITS)? as u64;
        let mut full_dec_geom = json!({
            "heads": heads, "kv_heads": kv_heads, "head_dim": 128, "kind": "full",
            "route": "decode", "kv_cache": formats.full.label(), "max_splits": DECODE_MAX_SPLITS,
            "split_chunk": DECODE_SPLIT_CHUNK, "per_row_splits": true,
            "record_bytes": kv.record_bytes
        });
        if full_bms_present {
            full_dec_geom["page_stride_bytes"] = json!(kv.page_bytes);
        }
        if rht {
            full_dec_geom["inverse_fused"] = json!(true);
        }
        add(
            make_spec(
                &names.attention_full_decode,
                &full_ptrs,
                b"iii",
                128,
                &[("scratch", full_scratch)],
                full_dec_geom,
            ),
            true,
        );
        add(
            make_spec(
                &names.attention_swa_prefill,
                SWA_ATTN_POINTERS,
                b"i",
                4096,
                &[("scratch", 1024)],
                json!({
                    "heads": heads, "kv_heads": kv_heads, "head_dim": 128, "kind": "swa",
                    "route": "prefill", "ring_rows": kv.ring.rows, "window": 2048,
                    "kv_cache": formats.sliding.label(), "max_splits": 1, "split_chunk": 0,
                    "record_bytes": kv.sliding_record_bytes
                }),
            ),
            false,
        );
        let swa_cap = if kv.ring.rows == 2112 { 64u32 } else { 128u32 };
        let swa_scratch =
            attention_scratch_bytes(heads, swa_cap as usize, SWA_DECODE_MAX_SPLITS)? as u64;
        add(
            make_spec(
                &names.attention_swa_decode,
                SWA_ATTN_POINTERS,
                b"i",
                swa_cap,
                &[("scratch", swa_scratch)],
                json!({
                    "heads": heads, "kv_heads": kv_heads, "head_dim": 128, "kind": "swa",
                    "route": "decode", "ring_rows": kv.ring.rows, "window": 2048,
                    "kv_cache": formats.sliding.label(), "max_splits": SWA_DECODE_MAX_SPLITS,
                    "split_chunk": DECODE_SPLIT_CHUNK, "per_row_splits": true,
                    "record_bytes": kv.sliding_record_bytes
                }),
            ),
            true,
        );
        add(
            make_spec(
                &names.swa_commit,
                SWA_COMMIT_POINTERS,
                b"i",
                4096,
                &[],
                json!({
                    "heads": heads, "kv_heads": kv_heads, "head_dim": 128,
                    "ring_rows": kv.ring.rows, "kv_cache": formats.sliding.label(),
                    "record_bytes": kv.sliding_record_bytes
                }),
            ),
            true,
        );
        if let Some(layout) = formats.full.bms_layout() {
            let owner = SealOwner::Rows {
                layout,
                kv_heads,
                k_dim: 128,
                v_dim: 128,
            };
            let g = owner.geometry();
            for (name, from) in [
                (names.bms_seal.as_deref().unwrap(), false),
                (names.bms_seal_from.as_deref().unwrap(), true),
            ] {
                let (ptrs, _, mode) = cuteafd_core::bms_seal_abi(from);
                add(
                    make_spec(
                        name,
                        ptrs,
                        &cuteafd_core::bms_seal_scalar_kinds(from),
                        4096,
                        &[],
                        json!({
                            "mode": mode, "kv_format": g.kv_format, "kv_cache": g.kv_format,
                            "kv_heads": g.kv_heads, "k_dim": g.k_dim, "v_dim": g.v_dim,
                            "bms_version": KV_BMS_PAGE_VERSION, "kv_bms_page_version": KV_BMS_PAGE_VERSION,
                            "page_rows": g.page.rows, "block_rows": KV_BMS_BLOCK_ROWS,
                            "record_bytes": g.page.record, "header_bytes": g.page.header,
                            "page_stride_bytes": g.page.stride(), "staging_channels": g.channels,
                            "staging_row_bytes": g.channels * 2
                        }),
                    ),
                    false,
                );
            }
        }
        Ok(specs)
    }

    #[test]
    fn validate_rank_specs_covers_all_kv_formats_tp1_tp2_and_live_twins() -> Result<()> {
        let c = cfg();
        let all_full = [
            Fmt::Bf16,
            Fmt::Fp8,
            Fmt::I8,
            Fmt::I8I4,
            Fmt::I4,
            Fmt::I8I4m,
            Fmt::I4m,
            Fmt::I8I4mr,
            Fmt::I4mr,
        ];
        let all_swa = [Fmt::Bf16, Fmt::Fp8, Fmt::I8];
        for world in [1usize, 2] {
            for decode_rows in [64usize, 128] {
                for &full in &all_full {
                    for &sliding in &all_swa {
                        let formats = MuseKvFormats { full, sliding };
                        let kv = KvLayout::new(&c, world, formats, decode_rows as u64)?;
                        let specs = synthetic_specs(&c, world, formats, decode_rows, true)?;
                        let missing = validate_rank_specs(
                            &c,
                            world,
                            &kv,
                            formats,
                            decode_rows,
                            4096,
                            |n| specs.get(n).with_context(|| format!("missing {n}")),
                            |n| Ok(specs.get(n)),
                        )?;
                        assert!(missing.is_empty(), "world={world} d={decode_rows} {formats:?}");

                        let exact_only = synthetic_specs(&c, world, formats, decode_rows, false)?;
                        let missing = validate_rank_specs(
                            &c,
                            world,
                            &kv,
                            formats,
                            decode_rows,
                            4096,
                            |n| exact_only.get(n).with_context(|| format!("missing {n}")),
                            |n| Ok(exact_only.get(n)),
                        )?;
                        assert_eq!(missing.len(), 6);
                    }
                }
            }
        }
        // Fail-closed contract checks: wrong scratch, wrong ring_rows, missing v_signs.
        let formats = MuseKvFormats { full: Fmt::I4mr, sliding: Fmt::I8 };
        let kv = KvLayout::new(&c, 1, formats, 64)?;
        let mut bad = synthetic_specs(&c, 1, formats, 64, true)?;
        bad.get_mut("glimmer_attention_full_decode_kv_i4mr")
            .unwrap()
            .scratch
            .insert("scratch".into(), 1024);
        assert!(validate_rank_specs(
            &c, 1, &kv, formats, 64, 4096,
            |n| bad.get(n).with_context(|| format!("missing {n}")),
            |n| Ok(bad.get(n)),
        )
        .is_err());

        let mut bad_ring = synthetic_specs(&c, 1, formats, 64, true)?;
        bad_ring
            .get_mut("glimmer_swa_commit_kv_i8")
            .unwrap()
            .geometry["ring_rows"] = json!(2176);
        assert!(validate_rank_specs(
            &c, 1, &kv, formats, 64, 4096,
            |n| bad_ring.get(n).with_context(|| format!("missing {n}")),
            |n| Ok(bad_ring.get(n)),
        )
        .is_err());

        let filter = AttentionProgramFilter::for_rank(1, formats, 2112, true)?;
        assert!(filter.matches("glimmer_attention_full_decode_kv_i4mr"));
        assert!(filter.matches("glimmer_attention_full_decode_kv_i4mr_live"));
        assert!(filter.matches("glimmer_bms_seal_kv_i4m"));
        assert!(!filter.matches("glimmer2_attention_full_decode_kv_i4mr"));
        assert!(!filter.matches("glimmer_attention_full_decode_kv_bf16"));
        Ok(())
    }

    #[test]
    #[ignore = "requires GLIMMER_STAGEB_SMOKE_MANIFEST pointing to a built PROGRAMS.json"]
    fn validate_real_exported_manifest_when_provided() -> Result<()> {
        let path = std::env::var("GLIMMER_STAGEB_SMOKE_MANIFEST").context(
            "set GLIMMER_STAGEB_SMOKE_MANIFEST=/path/to/PROGRAMS.json when running this --ignored manifest audit",
        )?;
        let raw: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
        let specs = parse_manifest_specs(&raw)?;
        let c = cfg();
        let mut checked = 0usize;
        for world in [1usize, 2] {
            let prefix = if world == 1 { "glimmer" } else { "glimmer2" };
            if !specs.contains_key(&format!("{prefix}_attn_gate")) {
                continue;
            }
            for &full in &[
                Fmt::Bf16,
                Fmt::Fp8,
                Fmt::I8,
                Fmt::I8I4,
                Fmt::I4,
                Fmt::I8I4m,
                Fmt::I4m,
                Fmt::I8I4mr,
                Fmt::I4mr,
            ] {
                let full_name = format!(
                    "{prefix}_attention_full_decode{}",
                    cuteafd_loader_muse_glimmer::families::muse_glimmer::kv_program_suffix(full)
                );
                if !specs.contains_key(&full_name) {
                    continue;
                }
                for &sliding in &[Fmt::Bf16, Fmt::Fp8, Fmt::I8] {
                    let swa_name = format!(
                        "{prefix}_qk_norm_rope_swa{}",
                        cuteafd_loader_muse_glimmer::families::muse_glimmer::kv_program_suffix(
                            sliding
                        )
                    );
                    if !specs.contains_key(&swa_name) {
                        continue;
                    }
                    for decode_rows in [64usize, 128] {
                        let formats = MuseKvFormats { full, sliding };
                        let kv = KvLayout::new(&c, world, formats, decode_rows as u64)?;
                        let names =
                            AttentionProgramNames::for_config(world, formats, kv.ring.rows)?;
                        if !specs.contains_key(&names.attention_swa_decode) {
                            continue;
                        }
                        let missing = validate_rank_specs(
                            &c,
                            world,
                            &kv,
                            formats,
                            decode_rows,
                            4096,
                            |n| specs.get(n).with_context(|| format!("missing {n}")),
                            |n| Ok(specs.get(n)),
                        )?;
                        assert!(
                            missing.is_empty(),
                            "real manifest {path} missing live twins for world={world} d={decode_rows} {formats:?}: {missing:?}"
                        );
                        checked += 1;
                    }
                }
            }
        }
        let mut dense_checked = 0usize;
        if raw["families"].get("dense_trellis_k6").is_some() {
            use cuteafd_ffi::dense_trellis::{
                validate_fitq_abi, validate_package_a8, validate_package_a8_decode_striped,
                validate_package_geometry_bits, DenseTrellisPolicy, TrellisDType,
            };
            validate_fitq_abi(&raw)?;
            for &(shape, k, n, side, out_dtype_str) in
                cuteafd_loader_muse_glimmer::families::muse_glimmer::testing::GLIMMER_EXPORT_SHAPES
            {
                let out_dtype = if out_dtype_str == "f32" {
                    TrellisDType::F32
                } else {
                    TrellisDType::Bf16
                };
                validate_package_geometry_bits(&raw, k, n, side, 6, "fitq_q4k6", 4096, out_dtype)
                    .with_context(|| format!("real manifest exact geometry for {shape}"))?;
                let a8 = validate_package_a8(&raw, k, n, side, 6, "fitq_q4k6", 4096)?
                    .with_context(|| format!("real manifest missing a8_program for {shape}"))?;
                assert!(!a8.programs.is_empty());
                let policy = DenseTrellisPolicy::from_geometry_metadata(
                    &raw["families"]["dense_trellis_k6"],
                    k,
                    n,
                    side,
                    6,
                    "fitq_q4k6",
                )?;
                if let Some(a8d_names) = &policy.a8_decode {
                    for decode_rows in [64usize, 128] {
                        let a8d = validate_package_a8_decode_striped(
                            &raw,
                            k,
                            n,
                            side,
                            6,
                            "fitq_q4k6",
                            decode_rows,
                        )?
                        .with_context(|| {
                            format!("real manifest missing a8_decode programs for {shape}")
                        })?;
                        assert_eq!(a8d.capacity_rows, 64);
                    }
                    assert!(
                        a8d_names.input.len() < 128 && a8d_names.core.len() < 128,
                        "program name >= 128 bytes: {} / {}",
                        a8d_names.input,
                        a8d_names.core
                    );
                }
                for base in [policy.native_input.as_str(), policy.output_program.as_str()] {
                    let live = cuteafd_ffi::live_program_name(base);
                    assert!(
                        base.len() < 128 && live.len() < 128,
                        "program name >= 128 bytes: {base} / {live}"
                    );
                    let base_spec = specs.get(base).with_context(|| format!("missing {base}"))?;
                    let live_spec = specs.get(&live).with_context(|| format!("missing {live}"))?;
                    cuteafd_ffi::validate_live_twin(base_spec, live_spec, &[])
                        .with_context(|| format!("invalid live twin {live}"))?;
                }
                // Non-fused A16 core `_live` twins are compiled at 64 rows (base exact core is 4096).
                let native_live_name = cuteafd_ffi::live_program_name(&policy.native);
                assert!(native_live_name.len() < 128, "program name >= 128 bytes: {native_live_name}");
                let native_base = specs
                    .get(&policy.native)
                    .with_context(|| format!("missing {}", policy.native))?;
                let native_live = specs
                    .get(&native_live_name)
                    .with_context(|| format!("missing {native_live_name}"))?;
                let mut expected_ptrs = native_base.pointers.clone();
                expected_ptrs.push(LIVE_ROWS_POINTER.to_owned());
                ensure!(
                    native_live.capacity_rows == 64
                        && native_live.geometry["max_rows"] == 64
                        && native_live.geometry["live_rows"] == true
                        && native_live.geometry["fitq_abi"] == 1
                        && native_live.pointers == expected_ptrs
                        && native_live.scalar_kinds == native_base.scalar_kinds
                        && native_live.scratch.get("partial").copied()
                            == Some((64 * k.div_ceil(1024) * n * 4) as u64),
                    "invalid non-fused live core twin {native_live_name}: cap={} geom={} scratch={:?}",
                    native_live.capacity_rows,
                    native_live.geometry,
                    native_live.scratch,
                );
                dense_checked += 1;
            }
            assert_eq!(dense_checked, 10);
        }
        assert!(
            checked > 0 || dense_checked > 0,
            "GLIMMER_STAGEB_SMOKE_MANIFEST={path} matched zero Muse-Glimmer configurations"
        );
        Ok(())
    }
}
