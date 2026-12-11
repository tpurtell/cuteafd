//! MiniMax Design B BMS pages (RFC #402): the program gate, prefill unit and seal planning,
//! the writers' staging-slot tables and the seal launches over every rank's planes.
//!
//! Every MiniMax layer is a BMS layer of the rank storing it. The writer (`minimax_kv_pack`,
//! `minimax_kv_pack_h2`) stages a request's open page; the seal programs
//! (`minimax[_h2]_bms_seal{suffix}` from staging, `minimax[_h2]_bms_seal_from{suffix}` from a
//! launch's rows) write a completed page's records and headers. Prefill
//! seals around each layer's attention per segment ([`LayerSeal`]); decode and verify seal
//! after the host commit through the shared scheduler ([`Sealers`] as `Backend::bms_sealer`).
use super::cache::{PageBank, PAGE_ROWS};
use crate::shared::bms_kernels::{bind_seals, require_exported, PreparedProgramSealer, PreparedRankSealer,
    SealLayer, SealOwner};
use crate::shared::bms_seal::{BmsPageSealer, PrefillSealer};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{prefill_stages, prefill_unit_end, BmsKernelsNotExported, GqaBmsKvLayout};
use cuteafd_ffi::{minimax_m3::{bms_seal_exports, bms_seal_prefix, forward::Kind, KvLayout, Mode, KV_HEAD_DIM},
    programs::Programs};
use std::ops::Range;

/// The family named in BMS refusals.
const FAMILY: &str = "minimax_m3";

/// Every program a BMS launch binds: its record writer, its decode (at `decode_rows`) and
/// extend readers, and both seals of its rank geometry (`heads`: TP2 ranks of two KV heads).
pub(crate) fn program_names(layout: GqaBmsKvLayout, heads: bool, decode_rows: u32) -> Vec<String> {
    let kv = KvLayout::Bms(layout);
    let writer = if heads { Kind::KvPackHeads } else { Kind::KvPack };
    [writer.export_name(kv), Mode::AttentionDecode.export_name(heads, decode_rows, kv),
        Mode::AttentionExtend.export_name(heads, decode_rows, kv)].into_iter().chain(bms_seal_exports(heads, layout)).collect()
}

/// Fail closed, before any allocation, unless the manifest exports every program a BMS
/// layout binds; every other record passes untouched.
pub(crate) fn require_kernels(kv: KvLayout, heads: bool, decode_rows: u32, exported: impl Fn(&str) -> bool)
    -> Result<(), BmsKernelsNotExported> {
    let Some(layout) = kv.bms() else { return Ok(()) };
    require_exported(FAMILY, "GQA_KV_CACHE", layout.label(), &program_names(layout, heads, decode_rows), exported)
}

/// [`require_kernels`] against a parsed PROGRAMS.json.
pub(crate) fn require_manifest(kv: KvLayout, heads: bool, decode_rows: u32, manifest: &serde_json::Value)
    -> Result<(), BmsKernelsNotExported> {
    let programs = manifest["programs"].as_array().map(Vec::as_slice).unwrap_or_default();
    require_kernels(kv, heads, decode_rows, |name| programs.iter().any(|entry| entry["name"] == name))
}

/// The attention reader of a launch. Decode and verify rows are native decode queries (at most
/// one seal block under BMS, [`BmsStaging`](cuteafd_core::BmsStaging)) and always bind the
/// decode reader, whose launch traits are the raw decode realization speculation must match;
/// only prefill segments bind the extend reader.
pub(crate) const fn reader(decode: bool) -> Mode {
    if decode { Mode::AttentionDecode } else { Mode::AttentionExtend }
}

/// The units of one prefill call `[start, end)`, each at most `rows` wide (at least one
/// page): BMS pages end every unit but the last on a page boundary, and a unit resuming
/// inside a page by that page's end ([`prefill_unit_end`]).
pub(crate) fn call_units(start: usize, end: usize, rows: usize) -> Result<Vec<Range<usize>>> {
    let mut units = Vec::new();
    let mut first = start;
    while first < end {
        let last = prefill_unit_end(first, end, rows)?;
        units.push(first..last);
        first = last;
    }
    Ok(units)
}

/// Each row's staging slot in a BMS writer's table: decode and verify stage every row in
/// the request's slot; prefill stages a row of `unit` (a call ending at `end`) only when a
/// seal reads it from staging ([`prefill_stages`]), else `-1`.
pub(crate) fn staging_slots(slot: usize, unit: Range<usize>, end: usize, decode: bool) -> Result<Vec<i32>> {
    let slot = i32::try_from(slot)?;
    Ok(unit.clone().map(|position| if decode || prefill_stages(position, &unit, end) { slot } else { -1 }).collect())
}

/// The seals of one prefill segment: the request in `slot` on `units` runs `unit` of a call
/// ending at `end`, its rows first in the segment's own writer launch.
pub(crate) fn segment_seals(slot: usize, units: &[u32], unit: Range<usize>, end: usize) -> Result<PrefillSealer> {
    let mut seals = PrefillSealer::default();
    seals.member(i32::try_from(slot)?, units, PAGE_ROWS, unit, end, 0)?;
    Ok(seals)
}

/// One BMS layer's prefill seals of one segment, around that layer's attention.
#[derive(Clone, Copy)]
pub(crate) struct LayerSeal<'s> {
    pub sealer: &'s dyn BmsPageSealer,
    pub seals: &'s PrefillSealer,
    /// Global layer index; non-owning ranks have no layer plane.
    pub layer: usize,
}

impl LayerSeal<'_> {
    /// Seal the pages below the call's last page before `attention`, the call's final page
    /// after it (RFC C4): its rows see their own page open, exactly as decode would.
    pub fn around<T>(seal: Option<Self>, attention: impl FnOnce() -> Result<T>) -> Result<T> {
        if let Some(seal) = seal { seal.seals.before_attention(seal.sealer, seal.layer)?; }
        let output = attention()?;
        if let Some(seal) = seal { seal.seals.after_attention(seal.sealer, seal.layer)?; }
        Ok(output)
    }
}

/// One BMS layer's prefill seals of every segment of a launch, in segment order.
#[derive(Clone, Copy)]
pub(crate) struct LayerSeals<'s> {
    pub sealers: &'s [&'s dyn BmsPageSealer],
    pub segments: &'s [&'s PrefillSealer],
    pub layer: usize,
}

impl<'s> LayerSeals<'s> {
    /// Segment `index`'s seals.
    pub fn segment(&self, index: usize) -> Result<LayerSeal<'s>> {
        Ok(LayerSeal { sealer: *self.sealers.get(index).context("MiniMax BMS segment without its prepared member")?, layer: self.layer,
            seals: self.segments.get(index).context("MiniMax BMS segment without its seals")? })
    }
}

/// The pools of one layer's sealed planes, in staging plane order: the K plane only when the
/// keys carry means.
fn sealed_planes(layout: GqaBmsKvLayout) -> Vec<&'static str> {
    layout.key_means().then_some("keys").into_iter().chain(["values"]).collect()
}

/// The seal owner of a rank's planar pages ([`SealOwner::Planes`]), checked against the
/// loader's staging channels and plane offsets.
fn seal_owner(plan: cuteafd_loader::families::minimax_m3::execution::MsaBms) -> Result<SealOwner> {
    ensure!(plan.layout != GqaBmsKvLayout::I8I4mr, "MiniMax does not support i8:i4mr rotated BMS KV");
    let named = if plan.layout.rotated() { GqaBmsKvLayout::I4mr } else { GqaBmsKvLayout::I4m };
    let owner = SealOwner::Planes { layout: plan.layout, kv_heads: plan.kv_heads as usize, dim: KV_HEAD_DIM, named };
    ensure!(owner.channels() == plan.channels()
        && owner.plane_channels() == (0..plan.planes()).map(|plane| plan.plane_offset(plane)).collect::<Vec<_>>(),
        "MiniMax BMS staging differs from its seal planes");
    Ok(owner)
}

/// Every rank's prepared seal banks, bound as one all-rank issuer.
pub(crate) struct Sealers<'a> {
    pub(super) prepared: PreparedProgramSealer<'a>,
    pub(super) prefill_span_rows: usize,
}

impl<'a> Sealers<'a> {
    /// Bind each rank's exported seal program to its bank's pool, staging and launch rows.
    pub fn bind(programs: &Programs<'a>, banks: &[std::rc::Rc<PageBank<'a>>], heads: bool) -> Result<Self> {
        let mut ranks = Vec::with_capacity(banks.len());
        let mut prefill_span_rows = None;
        let mut admitted_pinned = 0u64;
        for bank in banks {
            let bms = bank.bms.as_ref().context("MiniMax BMS seal over a bank without BMS pages")?;
            let plan = bms.plan;
            ensure!(prefill_span_rows.is_none_or(|rows| rows == plan.prefill_span_rows),
                "MiniMax BMS prefill span differs across ranks");
            prefill_span_rows = Some(plan.prefill_span_rows);
            admitted_pinned = admitted_pinned.checked_add(plan.seal_banks()?.bytes()?)
                .context("MiniMax BMS pinned bytes overflow")?;
            ensure!(bank.readers().iter().all(|reader| reader.raw == bank.stream.raw),
                "MiniMax BMS seals launch on the bank's one stream");
            let staging = plan.staging()?;
            // Planar pages on agy's locked MiniMax BMS ABI: every sealed plane is a one-plane
            // `i4m` page read at its offset inside the row-major `[K | V]` (`[V]`) rows.
            let owner = seal_owner(plan)?;
            let program = bind_seals(bank.stream.device, programs, bms_seal_prefix(heads), plan.layout.program_suffix(), owner)?;
            let layers = (0..bank.model_layers).map(|layer| {
                if !bank.layers.contains(&layer) { return Ok(None); }
                let local = layer - bank.layers.start;
                let at = staging.offset(0, local).context("MiniMax BMS staging layer outside its owner")?;
                let pools = sealed_planes(plan.layout).into_iter().map(|pool| bank.plane(&format!("layer.{layer}.{pool}")))
                    .collect::<Result<Vec<_>>>()?;
                Ok(Some(SealLayer { staging: bms.staging().ptr.wrapping_byte_add(at), rows: bms.launch_rows().ptr, pools }))
            }).collect::<Result<Vec<_>>>()?;
            // SAFETY: the bank's stream, seal list, staging, launch rows and K/V planes are its
            // admitted owners on its device (`PageBank` checked each against admission), held by
            // the storage whose `bms` sealers drop before its banks; each plane's `Cp` channels at
            // its offset inside every `C`-channel row stay inside every slot's staging rows, the
            // widest launch's rows and its whole pool; the programs were bound on that device
            // after their geometry check.
            let [prefill, commit] = bms.seal_banks()?;
            let rank = unsafe { PreparedRankSealer::new(bank.stream.device, bank.stream.raw, program, prefill, commit,
                crate::shared::bms_kernels::staging_slot_stride(staging)?, layers, plan.launch_rows as usize)? };
            ranks.push(rank);
        }
        let prepared = PreparedProgramSealer::new(ranks)?;
        let snapshot = cuteafd_ffi::memory_ledger::snapshot();
        let name = cuteafd_core::KV_BMS_SEAL_UPLOAD_OWNER;
        let pinned = snapshot.by_owner(cuteafd_ffi::memory_ledger::Space::Pinned, -1)
            .get(name).copied().unwrap_or(0) as u64;
        let allocations: usize = snapshot.rows.iter().filter(|row|
            row.key.space == cuteafd_ffi::memory_ledger::Space::Pinned && row.key.owner == Some(name))
            .map(|row| row.allocations).sum();
        ensure!(pinned == admitted_pinned && allocations == 2 * banks.len(),
            "MiniMax BMS pinned mirrors {pinned} B/{allocations} != admitted {admitted_pinned} B/{}", 2 * banks.len());
        Ok(Self { prepared, prefill_span_rows: prefill_span_rows.context("MiniMax BMS needs ranks")? })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::bms_seal::{BmsSeal, RecordingSealer, SealSite, FROM_STAGING};
    use cuteafd_core::GqaBmsKvLayout::*;

    /// One launch-rows scratch serves every layer: each layer's `kv` writer precedes its seals
    /// in `enqueue_impl`, and [`LayerSeal::around`] enqueues the launch-row seals before its
    /// attention returns, so they precede the next layer's writer.
    #[test]
    fn layer_seals_precede_the_next_layers_writer() -> Result<()> {
        use crate::shared::bms_seal::{assert_layer_seal_order, LoggingSealer};
        let log = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let sealer = LoggingSealer(log.clone());
        let mut seals = PrefillSealer::default();
        seals.member(1, &[3, 4, 5], 64, 0..130, 130, 0)?;
        for layer in 0..3 {
            log.borrow_mut().push(format!("write {layer}"));
            LayerSeal::around(Some(LayerSeal { sealer: &sealer, seals: &seals, layer }), || {
                log.borrow_mut().push(format!("attend {layer}"));
                Ok(())
            })?;
        }
        assert_layer_seal_order(&log.borrow(), 3);
        let source = include_str!("attention.rs");
        let writer = source.find("kernels.kv.kv(forward::KvBatch {").unwrap();
        assert!(writer < source.find("super::bms::LayerSeal::around(seal, ||").unwrap(), "the writer precedes its layer's seals");
        Ok(())
    }

    #[test]
    fn every_bms_value_refuses_until_its_programs_are_exported() {
        for layout in GqaBmsKvLayout::ALL {
            for (heads, rows) in [(false, 64), (true, 64), (false, 32)] {
                let names = program_names(layout, heads, rows);
                let error = require_kernels(KvLayout::Bms(layout), heads, rows, |_| false).unwrap_err();
                assert_eq!(error.missing, names.join(", "));
                assert_eq!((error.family, error.choice), ("minimax_m3", layout.label()));
                assert!(error.to_string().contains("PROGRAMS.json"), "{error}");
                let last = names.last().unwrap().clone();
                let partial = require_kernels(KvLayout::Bms(layout), heads, rows, |name| name != last).unwrap_err();
                assert_eq!(partial.missing, last);
                assert_eq!(require_kernels(KvLayout::Bms(layout), heads, rows, |_| true), Ok(()));
                let manifest = serde_json::json!({"programs": names.iter().map(|name| serde_json::json!({"name": name})).collect::<Vec<_>>()});
                assert_eq!(require_manifest(KvLayout::Bms(layout), heads, rows, &manifest), Ok(()));
                assert!(require_manifest(KvLayout::Bms(layout), heads, rows, &serde_json::json!({})).is_err());
            }
        }
        assert_eq!(program_names(I4m, false, 64), ["minimax_kv_pack_kv_i4m", "minimax_attention_decode_kv_i4m",
            "minimax_attention_extend_kv_i4m", "minimax_bms_seal_kv_i4m", "minimax_bms_seal_from_kv_i4m"]);
        // Rotated i4mr reuses base i4m sealers (zero duplicate *_i4mr sealers).
        assert_eq!(program_names(I4mr, false, 64), ["minimax_kv_pack_kv_i4mr", "minimax_attention_decode_kv_i4mr",
            "minimax_attention_extend_kv_i4mr", "minimax_bms_seal_kv_i4m", "minimax_bms_seal_from_kv_i4m"]);
        assert_eq!(program_names(I4mr, true, 64), ["minimax_kv_pack_h2_kv_i4mr",
            "minimax_attention_decode_h32_kv_i4mr", "minimax_attention_extend_h32_kv_i4mr",
            "minimax_h2_bms_seal_kv_i4m", "minimax_h2_bms_seal_from_kv_i4m"]);
        for heads in [false, true] {
            assert_eq!(program_names(I4m, heads, 64)[3..], bms_seal_exports(heads, I4m));
            assert_eq!(program_names(I4mr, heads, 64)[3..], bms_seal_exports(heads, I4m));
            let [staging, rows] = crate::shared::bms_kernels::seal_names(bms_seal_prefix(heads), I4m.program_suffix());
            assert_eq!(bms_seal_exports(heads, I4m), [staging, rows]);
        }
        // The checked-in MiniMax manifest exports no BMS program: unrotated values parse then fail
        // closed at the manifest gate; rotated i4mr fails closed publicly (and parses only under
        // --features bms-rht128-candidate); i8:i4mr stays refused everywhere.
        let installed: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../cuteafd-ffi/tests/fixtures/minimax_msa_programs.json")).unwrap();
        for layout in [I4m, I8I4m] {
            let kv = super::super::parse_target_kv(layout.label()).unwrap();
            assert_eq!(kv, KvLayout::Bms(layout));
            let error = require_manifest(kv, false, 64, &installed).unwrap_err();
            assert_eq!(error.missing, program_names(layout, false, 64).join(", "));
        }
        #[cfg(not(feature = "bms-rht128-candidate"))]
        assert!(super::super::parse_target_kv("i4mr").is_err(), "i4mr stays fail-closed publicly");
        #[cfg(feature = "bms-rht128-candidate")]
        {
            let kv = super::super::parse_target_kv("i4mr").unwrap();
            assert_eq!(kv, KvLayout::Bms(I4mr));
            let error = require_manifest(kv, false, 64, &installed).unwrap_err();
            assert_eq!(error.missing, program_names(I4mr, false, 64).join(", "));
        }
        assert!(super::super::parse_target_kv("i8:i4mr").is_err(), "i8:i4mr stays refused everywhere");
        // Every existing record passes without looking at the manifest.
        use cuteafd_core::GqaPlaneIntKvLayout as Int;
        for kv in [KvLayout::Fp8, KvLayout::Bf16, KvLayout::Integer(Int::I8), KvLayout::Integer(Int::I8I4), KvLayout::Integer(Int::I4)] {
            assert_eq!(require_kernels(kv, false, 64, |_| panic!("no BMS lookup")), Ok(()));
        }
    }

    #[test]
    fn family_operand_lists_match_the_shared_bms_kernel_contract() {
        use crate::shared::bms_kernels::writer_pointers;
        for kind in [Kind::KvPack, Kind::KvPackHeads] {
            let base = kind.pointer_names(KvLayout::Fp8);
            assert_eq!(base, ["k", "v", "slots", "key_cache", "value_cache"], "K1 writers keep their operands");
            for layout in [I4m, I8I4m] {
                assert_eq!(kind.pointer_names(KvLayout::Bms(layout)), writer_pointers(&base));
            }
            let mut rht_expected = writer_pointers(&base);
            rht_expected.extend(["k_signs", "v_signs"]);
            assert_eq!(kind.pointer_names(KvLayout::Bms(I4mr)), rht_expected);
        }
        assert_eq!(sealed_planes(I4m), ["keys", "values"]);
        assert_eq!(sealed_planes(I4mr), ["keys", "values"]);
        assert_eq!(sealed_planes(I8I4m), ["values"], "the i8 K plane has no means");
        // agy's locked ABI: row-major `[slot][layer][64][C]` staging and `[rows][C]` launch rows,
        // `[K | V]` rows for `i4m` (C = 2 Cp) and `[V]` for `i8:i4m` (C = Cp); each sealed plane
        // reads its Cp channels at `plane * Cp`, so the writer's strides are the shared ones.
        for (layout, planes) in [(I4m, 2), (I8I4m, 1)] {
            let plan = cuteafd_loader::families::minimax_m3::execution::MsaBms { layout, kv_heads: 4, layers: 3, slots: 2,
                decode_rows: 64, launch_rows: 128, prefill_span_rows: 256, marks: 0 };
            assert_eq!((plan.planes(), plan.plane_channels(), plan.channels()), (planes, 512, planes * 512));
            assert_eq!(plan.plane_offset(1), 512);
            let staging = plan.staging().unwrap();
            assert_eq!((staging.layers, staging.channels), (3, planes * 512));
            assert_eq!(crate::shared::bms_kernels::writer_scalars(staging, true).unwrap(),
                [cuteafd_ffi::programs::Scalar::I64((3 * 64 * planes * 512) as i64), cuteafd_ffi::programs::Scalar::I64((planes * 512) as i64)]);
            assert_eq!(plan.launch().channels, planes * 512);
        }
    }

    #[test]
    fn bms_verify_and_scoring_rows_bind_the_raw_decode_reader_at_every_width() {
        // Verify (verify_device) and BMS scoring (score_device) run as native decode queries.
        let backend = include_str!("backend.rs");
        let verify = backend.split_once("    fn verify_device(").unwrap().1.split_once("    fn score_device(").unwrap().0;
        assert!(verify.contains("self.decode(sequences, pool, true, true)"));
        let score = backend.split_once("    fn score_device(").unwrap().1.split_once("if let Some(retained)").unwrap().0;
        assert!(score.contains("if self.owners.storage.bms.is_some() {") && score.contains("return self.decode(sequences, pool, false, false);"));
        assert!(include_str!("attention.rs").contains("let attention = match super::bms::reader(decode) {"));
        assert_eq!(reader(true), Mode::AttentionDecode);
        assert_eq!(reader(false), Mode::AttentionExtend);
        for layout in GqaBmsKvLayout::ALL {
            for heads in [false, true] {
                let channels = if heads { 2 } else { 4 } * KV_HEAD_DIM;
                for width in 1..=64u32 {
                    // Admission binds the decode reader at its decode rows; every verify width fits it.
                    for decode_rows in width..=64 {
                        cuteafd_core::BmsStaging::new(1, 60, channels, decode_rows as usize).unwrap();
                        let name = reader(true).export_name(heads, decode_rows, KvLayout::Bms(layout));
                        assert_eq!(name, format!("minimax_attention_decode{}{}", if heads { "_h32" } else { "" },
                            layout.program_suffix()), "width {width} rows {decode_rows}");
                        assert_eq!(name, program_names(layout, heads, decode_rows)[1]);
                    }
                }
                // The m128 decode reader is never a BMS route: wider decode steps are refused.
                assert!(cuteafd_core::BmsStaging::new(1, 60, channels, 65).is_err());
            }
        }
    }

    #[test]
    fn the_scheduler_gets_a_sealer_only_for_bms_and_bms_snapshots_never_match_k1() {
        // Backend::bms_sealer is Storage::bms, bound only for a BMS layout.
        let backend = include_str!("backend.rs");
        assert!(backend.contains("self.owners.storage.bms.as_ref().map(|_| self as &dyn crate::shared::bms_seal::BmsPageSealer)"));
        assert!(include_str!("owners.rs").contains("admitted.kv_layout.bms().map(|_| super::bms::Sealers::bind("));
        let mut bms = Vec::new();
        for layout in GqaBmsKvLayout::ALL {
            for kv_heads in [2, 4] {
                bms.push(cuteafd_core::PrefixIdentity::new("minimax_msa_index_v1", KvLayout::Bms(layout).records(kv_heads)));
            }
        }
        use cuteafd_core::GqaPlaneIntKvLayout as Int;
        for kv in [KvLayout::Fp8, KvLayout::Bf16, KvLayout::Integer(Int::I8), KvLayout::Integer(Int::I8I4), KvLayout::Integer(Int::I4)] {
            for kv_heads in [2, 4] {
                let k1 = cuteafd_core::PrefixIdentity::new("minimax_msa_index_v1", kv.records(kv_heads));
                assert!(bms.iter().all(|identity| *identity != k1), "{kv:?}");
            }
        }
        let unique = bms.iter().enumerate().all(|(i, a)| bms.iter().skip(i + 1).all(|b| a != b));
        assert!(unique, "every BMS value and head count is its own snapshot identity");
    }

    #[test]
    fn call_units_end_on_pages_and_resume_mid_page_to_its_end() {
        assert_eq!(call_units(0, 8192, 2048).unwrap(), [0..2048, 2048..4096, 4096..6144, 6144..8192]);
        assert_eq!(call_units(0, 65, 2048).unwrap(), [0..65]);
        assert_eq!(call_units(100, 300, 128).unwrap(), [100..128, 128..256, 256..300]);
        assert_eq!(call_units(0, 300, 100).unwrap(), [0..64, 64..128, 128..192, 192..256, 256..300]);
        for units in [call_units(37, 5000, 1024).unwrap(), call_units(0, 4097, 4096).unwrap()] {
            for pair in units.windows(2) { assert_eq!(pair[0].end, pair[1].start); }
            let end = units.last().unwrap().end;
            for unit in &units { cuteafd_core::prefill_seals(unit.clone(), end).unwrap(); }
        }
        assert!(call_units(0, 100, 32).is_err(), "a unit narrower than a page");
    }

    #[test]
    fn writers_stage_decode_rows_and_only_the_prefill_rows_a_seal_reads_from_staging() {
        assert_eq!(staging_slots(5, 60..64, 61, true).unwrap(), [5; 4]);
        // A 130-row call: pages 0 and 1 seal from the launch's rows, page 2 stays open.
        let rows = staging_slots(3, 0..130, 130, false).unwrap();
        assert!(rows[..128].iter().all(|&slot| slot == -1) && rows[128..] == [3, 3]);
        // A mid-page resume stages its page whole; the next unit stages only the last page.
        assert_eq!(staging_slots(2, 100..128, 200, false).unwrap(), [2; 28]);
        let rows = staging_slots(2, 128..200, 200, false).unwrap();
        assert!(rows[..64].iter().all(|&slot| slot == -1) && rows[64..].iter().all(|&slot| slot == 2));
    }

    /// One prefill call of `prompt` rows from `start` in units of `rows`, `layers` layers, as
    /// the family runs it: each unit's segment seals around each layer's attention.
    fn prefill(start: usize, prompt: usize, rows: usize, layers: usize) -> Vec<String> {
        let sealer = RecordingSealer::default();
        let units: Vec<u32> = (0..prompt.div_ceil(64) as u32).map(|page| 100 + page).collect();
        let mut events = Vec::new();
        for unit in call_units(start, prompt, rows).unwrap() {
            let seals = segment_seals(3, &units, unit.clone(), prompt).unwrap();
            for layer in 0..layers {
                LayerSeal::around(Some(LayerSeal { sealer: &sealer, seals: &seals, layer }), || {
                    events.extend(sealer.launches.borrow_mut().drain(..).map(|launch| format!("{launch:?}")));
                    events.push(format!("attention {layer} {unit:?}"));
                    Ok(())
                }).unwrap();
                events.extend(sealer.launches.borrow_mut().drain(..).map(|launch| format!("{launch:?}")));
            }
        }
        events
    }

    fn seal(site: SealSite, pages: Range<u32>, start: impl Fn(u32) -> i32) -> String {
        format!("{:?}", (site, pages.map(|page| BmsSeal { slot: 3, unit: 100 + page, row: 0, start: start(page) })
            .collect::<Vec<_>>()))
    }

    #[test]
    fn prefill_seals_run_around_every_layers_attention() {
        let before = |layer| SealSite::PrefillBefore { layer };
        let after = |layer| SealSite::PrefillAfter { layer };
        let staged = |_| FROM_STAGING;
        // 64: nothing before attention; page 0 after it, from staging, in every layer.
        assert_eq!(prefill(0, 64, 4096, 2), [format!("attention 0 {:?}", 0..64), seal(after(0), 0..1, staged),
            format!("attention 1 {:?}", 0..64), seal(after(1), 0..1, staged)]);
        // 65: page 0 from the launch's rows before attention; page 1 stays open.
        assert_eq!(prefill(0, 65, 4096, 1), [seal(before(0), 0..1, |_| 0), format!("attention 0 {:?}", 0..65)]);
        // 128: page 0 before, page 1 after.
        assert_eq!(prefill(0, 128, 4096, 1), [seal(before(0), 0..1, |_| 0), format!("attention 0 {:?}", 0..128),
            seal(after(0), 1..2, staged)]);
        // 8192 in 4096-row units: each page once, the last after attention.
        assert_eq!(prefill(0, 8192, 4096, 1), [seal(before(0), 0..64, |page| 64 * page as i32),
            format!("attention 0 {:?}", 0..4096), seal(before(0), 64..127, |page| 64 * page as i32 - 4096),
            format!("attention 0 {:?}", 4096..8192), seal(after(0), 127..128, staged)]);
        // A mid-page resume at 100 (an exact restore): its page seals from staging before attention.
        let resumed = prefill(100, 200, 4096, 1);
        assert_eq!(resumed, [seal(before(0), 1..2, staged), format!("attention 0 {:?}", 100..128),
            seal(before(0), 2..3, |_| 0), format!("attention 0 {:?}", 128..200)]);
        assert!(prefill(0, 40, 4096, 3).iter().all(|event| event.starts_with("attention")));
    }
}
