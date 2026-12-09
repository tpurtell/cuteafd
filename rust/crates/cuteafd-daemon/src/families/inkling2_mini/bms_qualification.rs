//! Private A06 device-cache qualification, test-build only. The caller must
//! supply an already reconciled PrivateRuntime, exact pinned reference and
//! resolved checkpoint precision. No CLI or automatic physical entry point.
use super::super::inkling2::bms::{GLOBAL_VISITS, QualificationEvent};
use super::{
    cache::{MiniPrefix, Placement},
    startup::{PrivateRuntime, private_prefill_bursts},
};
use crate::shared::{
    bms_seal::{PrefillSealer, SealSite},
    prefill_pipeline::{Unit, UnitSegment},
};
use anyhow::{Context, Result, ensure};
use cuteafd_bench::{
    fidelity::{Run, verdict},
    fidelity_precision::Precision,
    reference::{Reference, Window},
};
use cuteafd_engine::prefix::{MarkSlot, PrefixFamily};
use cuteafd_ffi::CuteafdDeviceBuffer as Buffer;
use cuteafd_loader::families::inkling2_mini::Inkling2MiniConfig;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs::{File, OpenOptions},
    io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

const MANIFEST_SHA: &str = "a7276a3e4f10653614bfe8b591acc3b32878d8f88ff1bdf5d9cf22f189ade449";
const VOCAB: usize = 200058;
const ROWS: usize = 2040;
const CUTS: [usize; 3] = [1536, 1537, 1599];

struct Panel {
    reference: Reference,
    window: Window,
    generated: Window,
}

impl Panel {
    fn load(root: &Path) -> Result<Self> {
        let bytes = std::fs::read(root.join("manifest.json"))?;
        ensure!(
            format!("{:x}", Sha256::digest(&bytes)) == MANIFEST_SHA,
            "A06 reference manifest differs"
        );
        let manifest: Value = serde_json::from_slice(&bytes)?;
        let mut reference = cuteafd_bench::fidelity_dataset::load(root, &manifest)?;
        let index = reference
            .windows
            .iter()
            .position(|w| w.id == "a06")
            .context("A06 absent")?;
        let window = reference.windows.swap_remove(index);
        reference.windows.clear();
        window.validate(reference.vocab)?;
        ensure!(
            reference.vocab == VOCAB
                && window.tokens.len() == ROWS + 1
                && window.media.is_empty()
                && window.score_from == 1529
                && window.positions.len() == 512
                && window
                    .positions
                    .iter()
                    .enumerate()
                    .all(|(i, p)| p.pos == 1529 + i && p.next == window.tokens[p.pos]),
            "A06 reference row identities differ"
        );
        let mut generated = window.clone();
        generated.positions.retain(|p| window.roles[p.pos] == "gen");
        ensure!(
            generated.positions.iter().map(|p| p.pos).eq(1529..=1606),
            "A06 generated positions differ"
        );
        let trip = reference
            .expect
            .tripwires
            .as_ref()
            .context("A06 tripwires missing")?;
        ensure!(
            reference.expect.top1_min == 0.93
                && reference.expect.kl_max == 0.05
                && trip.confident_top1_min == 0.96
                && trip.top3_min == 0.97
                && trip.confident_drop_margin == 0.01
                && trip.top3_drop_margin == 0.005,
            "A06 calibrated expectations differ"
        );
        Ok(Self {
            reference,
            window,
            generated,
        })
    }

    fn verdict(
        &self,
        precision: &Precision,
        checkpoint: &str,
        path: &Path,
        arm: &str,
    ) -> Result<Value> {
        // Keep genuine checkpoint precision (including the reference-root
        // strict override). The sealed manifest's calibrated floors are an
        // independent gate, not permission to relabel the actual checkpoint.
        precision.validate()?;

        let mut file = File::open(path)?;
        let mut rows = Vec::new();
        for p in &self.generated.positions {
            file.seek(SeekFrom::Start(((p.pos - 1) * VOCAB * 4) as u64))?;
            let mut raw = vec![0; VOCAB * 4];
            file.read_exact(&mut raw)?;
            rows.push((
                p.pos,
                raw.chunks_exact(4)
                    .map(|r| f32::from_le_bytes(r.try_into().unwrap()))
                    .collect(),
            ));
        }
        let score = super::super::hy4_common::golden::score_window_direct_tail(
            &self.generated,
            &rows,
            VOCAB,
        );
        ensure!(
            score.positions == 78 && score.missing == 0 && score.non_finite == 0,
            "A06 generated evidence incomplete"
        );
        let run = Run {
            schema: "cuteafd.fidelity.run/2".into(),
            arm: arm.into(),
            checkpoint: checkpoint.into(),
            family: Some("inkling2_mini".into()),
            set_sha256: self.reference.set_sha256.clone(),
            reference_sha256: MANIFEST_SHA.into(),
            tier: precision.tier.name().into(),
            path_shape: "private teacher-forced prefill".into(),
            kl_kind: "reference-top1024-plus-tail".into(),
            verify_rows: None,
            dataset: None,
            reference_selection: None,
            standard_balance: None,
            engine: "cuteafd-private-mini-bms".into(),
            settings: json!({"scope":"one authentic A06 generated panel"}),
            seconds: 0.,
            score,
            floor_top1: self.reference.expect.top1_min,
            floor_kl: self.reference.expect.kl_max,
            precision: Some(precision.clone()),
            tripwire_expect: self.reference.expect.tripwires.clone(),
        };
        let canonical = verdict(&run);
        let expect = &self.reference.expect;
        let trip = expect.tripwires.as_ref().context("A06 tripwires absent")?;
        let generated = &run.score;
        let manifest_pass = generated.top1 + 1e-12 >= expect.top1_min
            && generated.kl.is_finite()
            && generated.kl <= expect.kl_max
            && generated
                .confident_top1
                .is_none_or(|v| v + 1e-12 >= trip.confident_top1_min)
            && generated.top3_contained + 1e-12 >= trip.top3_min
            && generated
                .groups("window")
                .values()
                .all(|w| w.top1 + 1e-12 >= 0.80);
        Ok(json!({"verdict":canonical, "precision":precision,
            "manifest_verdict":{"pass":manifest_pass,"expect":expect,"per_window_top1_floor":0.80},
            "generated_rows":run.score.records}))
    }
}

fn read_buffer(runtime: &PrivateRuntime<'_>, buffer: Buffer) -> Result<Vec<u8>> {
    let stream = &runtime.execution.requests.decode.stream;
    ensure!(
        buffer.device_id == stream.device.id,
        "A06 buffer belongs to another device"
    );
    let mut raw = vec![0; buffer.bytes];
    stream.device.run(|| {
        // SAFETY: live runtime retains buffer, and the D2H is ordered on its consumer stream.
        unsafe { stream.device.library.copy_d2h(&mut raw, buffer, stream.raw) }
    })?;
    Ok(raw)
}

struct Rows {
    file: BufWriter<File>,
    path: PathBuf,
    next: usize,
}

impl Rows {
    fn new(path: &Path, start: usize) -> Result<Self> {
        Ok(Self {
            file: BufWriter::new(OpenOptions::new().create_new(true).write(true).open(path)?),
            path: path.to_owned(),
            next: start + 1,
        })
    }

    fn push(&mut self, sequence: usize, position: usize, raw: &[u8]) -> Result<()> {
        ensure!(
            sequence == 0
                && position == self.next
                && !raw.is_empty()
                && raw.len() % (VOCAB * 4) == 0,
            "A06 missing, duplicated or shifted next-token row"
        );
        let n = raw.len() / (VOCAB * 4);
        ensure!(
            position + n - 1 <= ROWS
                && raw
                    .chunks_exact(4)
                    .all(|r| f32::from_le_bytes(r.try_into().unwrap()).is_finite()),
            "A06 nonfinite or out-of-range raw logits"
        );
        self.file.write_all(raw)?;
        self.next += n;
        Ok(())
    }
}

fn rank<'a, 'b>(
    runtime: &'a PrivateRuntime<'b>,
) -> Result<&'a super::super::inkling2::bms::RankBms<'b>> {
    runtime
        .execution
        .requests
        .cache
        .bms()
        .context("A06 private rank absent")
}

fn read_tile(
    device: crate::shared::memory::device::Device<'_>,
    logits: crate::shared::token_io::DeviceLogits,
) -> Result<Vec<u8>> {
    ensure!(
        logits.vocab == VOCAB && logits.stride == VOCAB && logits.rows > 0,
        "A06 output geometry differs"
    );
    let mut raw = vec![0; logits.rows * VOCAB * 4];
    let buffer = Buffer {
        ptr: logits.ptr as *mut libc::c_void,
        bytes: raw.len(),
        device_id: device.id,
        flags: 0,
    };
    device.run(|| {
        // SAFETY: the callback runs while the output owner and its producer stream are live.
        unsafe { device.library.copy_d2h(&mut raw, buffer, logits.stream) }
    })?;
    Ok(raw)
}

/// The sorted GLOBAL_VISITS are storage identities, not execution order.
/// The coda's physical slot 23 is visited after both repeated core passes.
fn validate_global_slots(ordered: &[usize]) -> Result<()> {
    let mut sorted = ordered.to_vec();
    sorted.sort_unstable();
    ensure!(
        sorted.as_slice() == GLOBAL_VISITS.as_slice(),
        "A06 ordered global visit slots must be the exact unique admitted set"
    );
    Ok(())
}

fn ordered_global_slots(cfg: &Inkling2MiniConfig) -> Result<Vec<usize>> {
    let ordered = cfg
        .visits()
        .iter()
        .filter(|v| !v.local)
        .map(|v| v.cache_slot)
        .collect::<Vec<_>>();
    validate_global_slots(&ordered)?;
    Ok(ordered)
}

fn runtime_global_slots(runtime: &PrivateRuntime<'_>) -> Result<Vec<usize>> {
    let ordered = ordered_global_slots(&runtime.execution.cfg)?;
    ensure!(
        runtime
            .execution
            .visits
            .iter()
            .filter(|v| !v.local)
            .map(|v| v.cache_slot)
            .eq(ordered.iter().copied()),
        "A06 actual execution visits differ from authentic config order"
    );
    Ok(ordered)
}

/// Retain every exact event, including sequence and full seal arguments, even
/// when the subsequent strict comparison fails. Never overwrite an earlier arm.
fn persist_and_compare_trace(
    path: &Path,
    expected: &[QualificationEvent],
    actual: &[QualificationEvent],
) -> Result<()> {
    let events =
        |values: &[QualificationEvent]| values.iter().map(|e| format!("{e:?}")).collect::<Vec<_>>();
    let mut file = OpenOptions::new().create_new(true).write(true).open(path)?;
    serde_json::to_writer_pretty(
        &mut file,
        &json!({
            "expected":events(expected),"actual":events(actual)
        }),
    )?;
    file.write_all(b"\n")?;
    file.sync_all()?;
    let first_difference = actual
        .iter()
        .zip(expected)
        .position(|(a, e)| a != e)
        .unwrap_or_else(|| actual.len().min(expected.len()));
    ensure!(
        actual == expected,
        "A06 writer/seal trace differs (first difference index {first_difference}, expected {} actual {}, evidence {})",
        expected.len(),
        actual.len(),
        path.display()
    );
    Ok(())
}

fn expected_prefill(
    placement: &Placement,
    end: usize,
    ordered: &[usize],
) -> Result<Vec<QualificationEvent>> {
    let mut expected = Vec::new();
    for burst in private_prefill_bursts(placement.len, end - placement.len, 64, 48)? {
        let burst_end = burst.last().context("empty burst")?.rows.end;
        for unit in burst {
            let mut sealer = PrefillSealer::default();
            sealer.member(
                placement.slot as i32,
                &placement.units,
                64,
                unit.rows.clone(),
                burst_end,
                0,
            )?;
            let [before, after] = sealer.lists();
            for &layer in ordered {
                expected.push(QualificationEvent::Writer {
                    layer,
                    rows: unit.rows.len(),
                });
                for (site, seals) in [
                    (SealSite::PrefillBefore { layer }, before),
                    (SealSite::PrefillAfter { layer }, after),
                ] {
                    if !seals.is_empty() {
                        expected.push(QualificationEvent::Seal {
                            site,
                            seals: seals.to_vec(),
                        });
                    }
                }
            }
        }
    }
    Ok(expected)
}

fn append(
    runtime: &mut PrivateRuntime<'_>,
    panel: &Panel,
    placement: &mut Placement,
    end: usize,
    rows: &mut Rows,
) -> Result<()> {
    let start = placement.len;
    let expected = expected_prefill(placement, end, &runtime_global_slots(runtime)?)?;
    let device = runtime.execution.requests.decode.stream.device;
    rank(runtime)?.start_qualification_trace();
    let executed = runtime.prefill_bounded(
        placement,
        &panel.window.tokens[start..end],
        &mut |seq, pos, logits| rows.push(seq, pos, &read_tile(device, logits)?),
    );
    let actual = rank(runtime)?.qualification_trace()?;
    let trace = persist_and_compare_trace(
        &rows
            .path
            .with_extension(format!("trace-{start}-{end}.json")),
        &expected,
        &actual,
    );
    // If execution itself refused, preserve that original cause while still
    // retaining the partial actual trace. On success the exact trace is mandatory.
    executed?;
    trace.with_context(|| format!("A06 writer/seal trace differs at frontier {end}"))?;
    ensure!(
        placement.len == end && rows.next == end + 1,
        "A06 prefill frontier differs"
    );
    println!("A06 frontier={end} writer_seal_events={actual:?}");
    Ok(())
}

fn new_placement(prefix: &MiniPrefix<'_>, units: Vec<u32>) -> Result<Placement> {
    let mut p = Placement {
        units,
        slot: 0,
        len: 0,
        state_len: 0,
        media: None,
    };
    prefix.bind_slot(&mut p, Some(ROWS))?;
    Ok(p)
}

fn capture(
    runtime: &PrivateRuntime<'_>,
    prefix: &MiniPrefix<'_>,
    p: &Placement,
    slot: MarkSlot,
) -> Result<Vec<u8>> {
    prefix
        .capture(slot, p, p.len)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    prefix.drain().map_err(|e| anyhow::anyhow!("{e}"))?;
    read_buffer(
        runtime,
        runtime.execution.requests.cache.mark(slot.0 as usize)?,
    )
}

fn sealed_pages(runtime: &PrivateRuntime<'_>, p: &Placement) -> Result<Vec<Vec<u8>>> {
    let cache = &runtime.execution.requests.cache;
    p.units
        .iter()
        .take(p.len / 64)
        .flat_map(|&page| {
            cache
                .layout
                .global_slots
                .iter()
                .map(move |&visit| (page, visit))
        })
        .map(|(page, visit)| read_buffer(runtime, cache.page(visit, page as usize)?))
        .collect()
}

fn compare_row(left: &[u8], right: &[u8]) -> Result<(bool, f64)> {
    ensure!(
        !left.is_empty() && left.len() == right.len() && left.len() % 4 == 0,
        "A06 comparison extent differs"
    );
    let mut max_abs = 0f64;
    for (l, r) in left.chunks_exact(4).zip(right.chunks_exact(4)) {
        let l = f32::from_le_bytes(l.try_into().unwrap());
        let r = f32::from_le_bytes(r.try_into().unwrap());
        ensure!(l.is_finite() && r.is_finite(), "A06 comparison nonfinite");
        max_abs = max_abs.max((f64::from(l) - f64::from(r)).abs());
    }
    Ok((left == right, max_abs))
}

fn compare(a: &Path, b: &Path, first: usize, count: usize, b_first: usize) -> Result<Value> {
    let mut a = BufReader::new(File::open(a)?);
    let mut b = BufReader::new(File::open(b)?);
    a.seek(SeekFrom::Start((first * VOCAB * 4) as u64))?;
    b.seek(SeekFrom::Start((b_first * VOCAB * 4) as u64))?;
    let mut left = vec![0; VOCAB * 4];
    let mut right = vec![0; VOCAB * 4];
    let mut changed = 0;
    let mut max_abs = 0f64;
    for _ in 0..count {
        a.read_exact(&mut left)?;
        b.read_exact(&mut right)?;
        let (equal, numerical) = compare_row(&left, &right)?;
        if !equal {
            changed += 1;
        }
        max_abs = max_abs.max(numerical);
    }
    Ok(
        json!({"byte_equal":changed==0,"rows":count,"different_rows":changed,"max_absolute_logit_difference":max_abs}),
    )
}

fn expected_decode(
    p: &Placement,
    start: usize,
    end: usize,
    ordered: &[usize],
) -> Result<Vec<QualificationEvent>> {
    let mut expected = ordered
        .iter()
        .map(|&layer| QualificationEvent::Writer {
            layer,
            rows: end - start,
        })
        .collect::<Vec<_>>();
    if end == 1536 {
        expected.push(QualificationEvent::Seal {
            site: SealSite::Commit,
            seals: super::super::inkling2::bms::commit_list(p.slot, &p.units, start, end)?,
        });
    }
    Ok(expected)
}

fn decode_two(
    runtime: &mut PrivateRuntime<'_>,
    panel: &Panel,
    prefix: &MiniPrefix<'_>,
    scratch: &Path,
    width: usize,
) -> Result<Vec<u8>> {
    let mut p = new_placement(prefix, (0..32).collect())?;
    let mut rows = Rows::new(scratch, 0)?;
    append(runtime, panel, &mut p, 1534, &mut rows)?;
    let mut result = Vec::new();
    while p.len < 1536 {
        let start = p.len;
        let end = start + width;
        let unit = Unit {
            index: 0,
            sequence: 0,
            segments: vec![UnitSegment {
                sequence: 0,
                rows: 0..width,
                tokens: start..end,
                prompt_end: true,
                snapshot: false,
                head: true,
            }],
            rows: start..end,
            layers: 0..48,
            slot: 0,
            barrier: false,
        };
        let expected = expected_decode(&p, start, end, &runtime_global_slots(runtime)?)?;
        rank(runtime)?.start_qualification_trace();
        let decoded = runtime.execution.decode_eager(
            std::slice::from_mut(&mut p),
            &[&panel.window.tokens[start..end]],
            &unit,
        );
        let actual = rank(runtime)?.qualification_trace()?;
        let trace = persist_and_compare_trace(
            &scratch.with_extension(format!("decode-trace-{start}-{end}.json")),
            &expected,
            &actual,
        );
        result.extend(read_tile(
            runtime.execution.requests.decode.stream.device,
            decoded?,
        )?);
        trace.context("A06 actual decode commit trace differs")?;
        ensure!(
            p.len == end && p.state_len == end,
            "A06 actual decode commit frontier differs"
        );
        println!("A06 decode width={width} frontier={end} events={expected:?}");
    }
    Ok(result)
}

/// The caller owns the sealed role/checkpoint/source fence. This test-build
/// function has no public route and cannot construct or bypass admission.
#[allow(dead_code)]
fn qualify(
    mut runtime: PrivateRuntime<'_>,
    panel: &Panel,
    precision: &Precision,
    checkpoint: &str,
    output: &Path,
) -> Result<()> {
    ensure!(
        runtime.solved.solved().pool_tokens == 8192
            && runtime.solved.solved().served_context() == 2048
            && runtime.execution.requests.cache.layout.sequences == 4
            && runtime.execution.requests.cache.mark_slots() >= 2
            && runtime.execution.graphs.is_none()
            && runtime.execution.draft.is_none()
            && runtime.execution.cfg.text.unpadded_vocab_size == VOCAB
            && runtime.receipt.breakdown.other_bytes == 0,
        "A06 actual private admission differs"
    );
    std::fs::create_dir(output)?;
    let backings = runtime
        .receipt
        .backings
        .iter()
        .map(|r| {
            json!({"id":r.allocation.id,"location":format!("{:?}",r.allocation.location),
        "address":r.address,"bytes":r.allocation.bytes})
        })
        .collect::<Vec<_>>();
    let addresses = runtime
        .receipt
        .backings
        .iter()
        .map(|r| r.address as usize)
        .collect::<Vec<_>>();
    std::fs::write(
        output.join("owners.json"),
        serde_json::to_vec_pretty(&json!({"backings":backings,
        "typed":runtime.receipt.typed_owners,"other_bytes":runtime.receipt.breakdown.other_bytes}))?,
    )?;
    let result = (|| {
        let prefix = MiniPrefix::for_execution(&runtime.execution);
        let unsplit = output.join("unsplit.raw");
        let mut p = new_placement(&prefix, (0..32).collect())?;
        let mut rows = Rows::new(&unsplit, 0)?;
        append(&mut runtime, panel, &mut p, ROWS, &mut rows)?;
        rows.file.flush()?;
        drop(rows);
        let unsplit_official = panel.verdict(precision, checkpoint, &unsplit, "unsplit")?;
        std::fs::write(
            output.join("unsplit.json"),
            serde_json::to_vec_pretty(&unsplit_official)?,
        )?;
        ensure!(
            unsplit_official["verdict"]["pass"] == true
                && unsplit_official["manifest_verdict"]["pass"] == true,
            "A06 official generated verdict failed"
        );
        let mut hold = false;
        for cut in CUTS {
            let cold = output.join(format!("cold-{cut}.raw"));
            let restored = output.join(format!("restore-{cut}.raw"));
            let mut p = new_placement(&prefix, (0..32).collect())?;
            let mut rows = Rows::new(&cold, 0)?;
            append(&mut runtime, panel, &mut p, cut, &mut rows)?;
            let mark = capture(&runtime, &prefix, &p, MarkSlot(0))?;
            let pages = sealed_pages(&runtime, &p)?;
            append(&mut runtime, panel, &mut p, ROWS, &mut rows)?;
            rows.file.flush()?;
            drop(rows);
            let cold_final_mark = capture(&runtime, &prefix, &p, MarkSlot(1))?;
            let cold_final_pages = sealed_pages(&runtime, &p)?;
            // Preserve sealed prefix physical pages only; the open page is
            // CarriedByMark and must not reuse the page the cold suffix sealed.
            let mut units: Vec<u32> = p.units[..cut / 64].to_vec();
            units.extend(32..32 + (32 - cut / 64) as u32);
            let mut r = new_placement(&prefix, units)?;
            prefix
                .restore(Some(MarkSlot(0)), &mut r, cut)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            prefix.drain().map_err(|e| anyhow::anyhow!("{e}"))?;
            let stage = read_buffer(&runtime, rank(&runtime)?.qualification_stage(r.slot)?)?;
            ensure!(
                stage.len() <= mark.len() && stage == mark[mark.len() - stage.len()..],
                "A06 restored staging differs from exact mark suffix"
            );
            ensure!(
                capture(&runtime, &prefix, &r, MarkSlot(1))? == mark
                    && sealed_pages(&runtime, &r)? == pages,
                "A06 restored mark or completed pages differ"
            );
            let mut rows = Rows::new(&restored, cut)?;
            append(&mut runtime, panel, &mut r, ROWS, &mut rows)?;
            rows.file.flush()?;
            drop(rows);
            ensure!(
                capture(&runtime, &prefix, &r, MarkSlot(1))? == cold_final_mark
                    && sealed_pages(&runtime, &r)? == cold_final_pages,
                "A06 final matched mark or completed pages differ"
            );
            let matched = compare(&cold, &restored, cut, ROWS - cut, 0)?;
            let cross = compare(&unsplit, &cold, 0, ROWS, 0)?;
            let official = panel.verdict(precision, checkpoint, &cold, "matched-cold")?;
            let delta = |metric: &str| -> Result<f64> {
                Ok(official["verdict"]["generated"][metric]
                    .as_f64()
                    .context("cold generated metric")?
                    - unsplit_official["verdict"]["generated"][metric]
                        .as_f64()
                        .context("unsplit generated metric")?)
            };
            let report = json!({"cut":cut,"matched_restore":matched,"cross_shape_unsplit":cross,
                "cross_shape_official_reference_delta":{"generated_top1":delta("top1")?,"generated_compact_kl":delta("kl")?},
                "official_generated":official,"mark_bytes":mark.len(),"sealed_plane_pages":pages.len(),
                "stage_bytes":stage.len(),"exact_mark_pages_and_stage":true,"exact_final_mark_and_pages":true});
            std::fs::write(
                output.join(format!("cut-{cut}.json")),
                serde_json::to_vec_pretty(&report)?,
            )?;
            ensure!(
                matched["byte_equal"] == true
                    && official["verdict"]["pass"] == true
                    && official["manifest_verdict"]["pass"] == true,
                "A06 strict matched restore or official generated verdict failed"
            );
            if cut == 1536 {
                ensure!(cross["byte_equal"] == true, "A06 aligned unsplit mismatch");
            } else if cross["byte_equal"] != true {
                hold = true;
            }
        }
        let a = decode_two(
            &mut runtime,
            panel,
            &prefix,
            &output.join("decode-width2-prefix.raw"),
            2,
        )?;
        let b = decode_two(
            &mut runtime,
            panel,
            &prefix,
            &output.join("decode-width1-prefix.raw"),
            1,
        )?;
        ensure!(a == b, "A06 decode same-context width2/1 raw bytes differ");
        std::fs::write(
            output.join("decode.json"),
            serde_json::to_vec_pretty(&json!({"width2_vs_width1_byte_equal":true,"rows":2}))?,
        )?;
        ensure!(
            !hold,
            "A06 off-boundary cross-shape differs: HOLD for master numerical/byte escalation"
        );
        Ok(())
    })();
    runtime.execution.terminate();
    drop(runtime);
    let live = cuteafd_ffi::memory_ledger::allocations();
    ensure!(
        !live.iter().any(|r| addresses.contains(&r.address)),
        "A06 owner backing survived retirement"
    );
    std::fs::write(
        output.join("retirement.json"),
        b"{\"all_reconciled_backing_addresses_retired\":true}\n",
    )?;
    result
}

#[test]
#[ignore = "requires the pinned authentic fidelity store; CPU-only"]
fn authentic_a06_panel_and_generated_targets() -> Result<()> {
    let root = std::env::var_os("CUTEAFD_MINI_A06_REFERENCE")
        .context("provide authentic sealed reference directory")?;
    let panel = Panel::load(Path::new(&root))?;
    assert_eq!(panel.window.positions[1536 - 1529].pos, 1536);
    assert_eq!(
        panel.window.positions[1599 - 1529].next,
        panel.window.tokens[1599]
    );
    println!(
        "A06 authentic tokens={} scored={} generated={}",
        panel.window.tokens.len(),
        panel.window.positions.len(),
        panel.generated.positions.len()
    );
    Ok(())
}

#[test]
fn exact_seal_schedule_spans_reviewed_boundaries() -> Result<()> {
    let cfg = fixture_config()?;
    let ordered = ordered_global_slots(&cfg)?;
    for cut in CUTS {
        let mut p = Placement {
            units: (0..32).collect(),
            slot: 0,
            len: 0,
            state_len: 0,
            media: None,
        };
        let prefix = expected_prefill(&p, cut, &ordered)?;
        p.len = cut;
        p.state_len = cut;
        let suffix = expected_prefill(&p, ROWS, &ordered)?;
        for trace in [&prefix, &suffix] {
            let writers = trace
                .iter()
                .filter_map(|e| match e {
                    QualificationEvent::Writer { layer, .. } => Some(*layer),
                    _ => None,
                })
                .collect::<Vec<_>>();
            assert!(writers.chunks(8).all(|chunk| chunk == ordered.as_slice()));
        }
        for visit in GLOBAL_VISITS {
            let sealed = prefix
                .iter()
                .chain(&suffix)
                .filter_map(|e| match e {
                    QualificationEvent::Seal {
                        site: SealSite::PrefillBefore { layer } | SealSite::PrefillAfter { layer },
                        seals,
                    } if *layer == visit => Some(seals.iter().map(|s| s.unit)),
                    _ => None,
                })
                .flatten()
                .collect::<Vec<_>>();
            assert_eq!(sealed, (0..31).collect::<Vec<_>>());
        }
    }
    Ok(())
}

fn fixture_config() -> Result<Inkling2MiniConfig> {
    let raw: Value = serde_json::from_str(include_str!(
        "../../../../cuteafd-loader/src/families/inkling2_mini/fixtures/config.json"
    ))?;
    Inkling2MiniConfig::from_hf(&raw)
}

#[test]
fn authentic_visit_order_and_exact_unique_storage_set() -> Result<()> {
    let cfg = fixture_config()?;
    let ordered = ordered_global_slots(&cfg)?;
    assert_eq!(ordered, [5, 11, 17, 29, 35, 41, 47, 23]);
    assert_ne!(ordered.as_slice(), GLOBAL_VISITS.as_slice());
    assert!(validate_global_slots(&[5, 11, 17, 29, 35, 41, 47, 47]).is_err());
    assert!(validate_global_slots(&ordered[..7]).is_err());
    assert!(validate_global_slots(&[5, 11, 17, 29, 35, 41, 47, 24]).is_err());
    Ok(())
}

#[test]
fn trace_wrong_order_rejected_and_both_arms_persisted() -> Result<()> {
    let ordered = ordered_global_slots(&fixture_config()?)?;
    let p = Placement {
        units: (0..32).collect(),
        slot: 0,
        len: 0,
        state_len: 0,
        media: None,
    };
    let expected = expected_prefill(&p, 64, &ordered)?;
    // Recreate the old *oracle* from real production schedule metadata.
    // These are not claimed physical traces; the negative test must refuse.
    let wrong_order = expected_prefill(&p, 64, &GLOBAL_VISITS)?;
    assert_ne!(expected, wrong_order);
    let dir = tempfile::tempdir()?;
    let red = dir.path().join("trace-red.json");
    assert!(persist_and_compare_trace(&red, &expected, &wrong_order).is_err());
    let receipt: Value = serde_json::from_reader(File::open(&red)?)?;
    assert_eq!(
        receipt["expected"].as_array().unwrap().len(),
        expected.len()
    );
    assert_eq!(
        receipt["actual"].as_array().unwrap().len(),
        wrong_order.len()
    );
    assert_ne!(receipt["expected"], receipt["actual"]);
    let green = dir.path().join("trace-green.json");
    persist_and_compare_trace(&green, &expected, &expected)?;
    let receipt: Value = serde_json::from_reader(File::open(&green)?)?;
    assert_eq!(receipt["expected"], receipt["actual"]);
    // Decode uses the same ordered writer visits and exact accepted commit.
    let mut p = p;
    p.len = 1534;
    p.state_len = 1534;
    for (a, b, commits) in [(1534, 1535, false), (1535, 1536, true), (1534, 1536, true)] {
        let trace = expected_decode(&p, a, b, &ordered)?;
        let writers = trace
            .iter()
            .filter_map(|e| match e {
                QualificationEvent::Writer { layer, .. } => Some(*layer),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(writers, ordered);
        assert_eq!(
            trace
                .iter()
                .filter(|e| matches!(
                    e,
                    QualificationEvent::Seal {
                        site: SealSite::Commit,
                        ..
                    }
                ))
                .count(),
            usize::from(commits)
        );
    }
    Ok(())
}

// Byte-comparator unit test, not a numerical model/reference fixture.
#[test]
fn byte_comparison_never_substitutes_numerical_equality() -> Result<()> {
    assert_eq!(
        compare_row(&1f32.to_le_bytes(), &1f32.to_le_bytes())?,
        (true, 0.)
    );
    assert_eq!(
        compare_row(&0f32.to_le_bytes(), &(-0f32).to_le_bytes())?,
        (false, 0.)
    );
    assert_eq!(
        compare_row(&1f32.to_le_bytes(), &2f32.to_le_bytes())?,
        (false, 1.)
    );
    assert!(compare_row(&f32::NAN.to_le_bytes(), &1f32.to_le_bytes()).is_err());
    assert!(compare_row(&1f32.to_le_bytes(), &[1, 2]).is_err());
    Ok(())
}

#[path = "bms_gate_entry.rs"]
mod gate_entry;

#[path = "bms_g9_harness.rs"]
mod g9;
