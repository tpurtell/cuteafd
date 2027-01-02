//! Speculative against plain decode over the same accepted tokens: logits and every committed plane must hold the
//! same bits, whatever was verified beside them.
use super::super::speculate::{self, DraftSeq, DraftTiming, MtpSeq, Verified};
use super::*;
use cuteafd_ffi::CuteafdDeviceBuffer;

/// The most drafts a sequence verifies here. A speculative step runs each of them and the token before.
const DRAFTS: usize = 3;

/// Fills the cache rows that an arm has yet to write.
const UNWRITTEN: u8 = 0xa5;

/// What one sequence verifies in a step, and how many of those rows it keeps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Member { rows: usize, kept: usize }

#[derive(Clone, Debug, PartialEq, Eq)]
struct Case { prompt: usize, members: Vec<Member> }

impl Case {
    fn rows(&self) -> usize { self.members.iter().map(|member| member.rows).sum() }
    /// Prompt tokens of one sequence, its verified rows and the token after them.
    fn tokens(&self) -> usize { self.prompt + DRAFTS + 2 }
    fn pages(&self) -> usize { self.members.len() * self.tokens().div_ceil(UNIT_ROWS) * UNIT_PAGES }
}

fn split_rows(rows: usize, sequences: usize) -> Vec<usize> {
    (0..sequences).map(|i| rows / sequences + usize::from(i < rows % sequences)).collect()
}

/// One packing per speculative width. A single anchor is plain decode.
pub(in super::super) fn verify_widths() -> impl Iterator<Item = Vec<usize>> {
    (2..=DECODE_ROWS).map(|rows| split_rows(rows, rows.div_ceil(DRAFTS + 1)))
}

/// Every step width from 1 to a full one with the fewest sequences, then full steps of more sequences with fewer drafts each.
fn width_cases() -> impl Iterator<Item = Case> {
    let few = std::iter::once(vec![1]).chain(verify_widths());
    few.chain([20, 32, 48, 63].map(|sequences| split_rows(DECODE_ROWS, sequences))).map(|widths| Case {
        prompt: PAGE_ROWS - 2,
        members: widths.into_iter().enumerate().map(|(i, rows)| Member { rows, kept: 1 + i % rows }).collect(),
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Arm { spec: bool, graphs: bool }

impl std::fmt::Display for Arm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {} graphs", if self.spec { "speculative" } else { "plain" }, if self.graphs { "with" } else { "without" })
    }
}

/// A committed row or state of one layer on one GPU.
struct Plane { layer: usize, what: String, buffer: CuteafdDeviceBuffer }

/// What one arm left of a sequence.
struct Outcome {
    /// Its kept rows' logits, then those of the plain step that follows.
    logits: Vec<Vec<f32>>,
    /// Its committed planes before that step.
    planes: Vec<(String, Vec<u8>)>,
}

/// The first committed plane and the first logits row in which `other` differs, and how much does.
fn difference(reference: &[Outcome], other: &[Outcome]) -> Option<String> {
    let mut found = Vec::new();
    let planes = || reference.iter().zip(other).enumerate().flat_map(|(sequence, (a, b))|
        a.planes.iter().zip(&b.planes).filter(|(a, b)| a != b).map(move |(a, _)| (sequence, &a.0)));
    if let Some((sequence, plane)) = planes().next() {
        found.push(format!("{} committed planes, first in sequence {sequence}: {plane}", planes().count()));
    }
    let differing = |a: &[f32], b: &[f32]| a.iter().zip(b).filter(|(a, b)| a.to_bits() != b.to_bits()).count() + a.len().abs_diff(b.len());
    let rows = || reference.iter().zip(other).enumerate().flat_map(|(sequence, (a, b))|
        a.logits.iter().zip(&b.logits).enumerate().filter(|(_, (a, b))| differing(a, b) > 0)
            .map(move |(row, (a, b))| (sequence, row, differing(a, b), a.len())));
    if let Some((sequence, row, values, vocab)) = rows().next() {
        found.push(format!("{} logits rows, first in sequence {sequence}, row {row}: {values} of {vocab} values", rows().count()));
    }
    let complete = reference.len() == other.len() && reference.iter().zip(other)
        .all(|(a, b)| a.planes.len() == b.planes.len() && a.logits.len() == b.logits.len());
    if !complete { found.push("the arms kept different rows".into()); }
    (!found.is_empty()).then(|| found.join("; "))
}

impl<'a> Qwen4Engine<'a> {
    /// The steps to compare with `tokens` at hand, and those that this launch can't hold. `widths` adds every width.
    fn speculation_cases(&self, tokens: usize, widths: bool) -> (Vec<Case>, Vec<Case>) {
        let alone = (1..=DRAFTS + 1).map(|kept| vec![Member { rows: DRAFTS + 1, kept }]);
        // Every pair of verified and kept rows, also sequences without a draft, and a full step.
        let every = (1..=DRAFTS + 1).flat_map(|rows| (1..=rows).map(move |kept| Member { rows, kept })).collect::<Vec<_>>();
        let full = (0..DECODE_ROWS / (DRAFTS + 1)).map(|i| Member { rows: DRAFTS + 1, kept: 1 + i % (DRAFTS + 1) }).collect::<Vec<_>>();
        // Verified rows cross a record page, an allocation unit and the dense context, or lie past it.
        let dense = self.cfg.dense_context();
        let mut cases = Vec::new();
        for prompt in [PAGE_ROWS - 2, dense - 2] { cases.extend(alone.clone().map(|members| Case { prompt, members })); }
        for prompt in [PAGE_ROWS - 2, dense - 2] { cases.push(Case { prompt, members: every.clone() }); }
        for prompt in [PAGE_ROWS - 2, UNIT_ROWS - 2, dense + 49] { cases.push(Case { prompt, members: full.clone() }); }
        if widths { for case in width_cases() { if !cases.contains(&case) { cases.push(case); } } }
        cases.into_iter().partition(|case| case.rows() <= self.decode_rows && case.members.len() <= self.slots && case.pages() <= self.pages
            && case.tokens() + case.members.len() <= tokens && case.tokens() <= self.max_context)
    }

    /// Verifies and commits known tokens as drafts, with every number of them accepted, and compares logits, K/V records,
    /// pooled index keys, index tails, GDN and PLE state with plain decode of the same tokens, without and with graphs. With MTP loaded, its
    /// drafting runs before each speculative step as in serving; what it proposes is ignored. `widths` adds a step of every width; replaying
    /// their graphs takes a larger `GPU_GRAPH_RESERVE` than serving does. Prints and returns what it left out.
    /// Run only before serving: this diagnostic owns its allocator and state slots.
    pub fn check_speculation(&self, tokens: &[u32], widths: bool) -> Result<Vec<String>> {
        let (cases, missing) = self.speculation_cases(tokens.len(), widths);
        let describe = |case: &Case| format!("prompt={}, sequences={}, rows={}, kept={}", case.prompt, case.members.len(), case.rows(),
            case.members.iter().map(|member| member.kept).sum::<usize>());
        let mut gaps = missing.iter().map(|case| format!("({}) needs {} slots, {} pages and {} tokens", describe(case),
            case.members.len(), case.pages(), case.tokens() + case.members.len())).collect::<Vec<_>>();
        if !self.graphs_on() { gaps.push("graphs are off".into()); }
        if self.weights.mtp.is_none() { gaps.push("MTP isn't loaded, nothing drafts between the steps".into()); }
        Self::report_gaps("qwen4 speculation check", &gaps);
        ensure!(!cases.is_empty(), "this launch can't hold any step of the Qwen speculation check");
        let mut failed = 0;
        for case in &cases {
            let differences = self.check_speculation_case(tokens, case, &|_, _| Ok(()))?;
            for (arm, difference) in &differences {
                println!("qwen4 speculation check ({}), {arm}: DIFFERS from plain decode without graphs: {difference}", describe(case));
            }
            if differences.is_empty() { println!("qwen4 speculation check ({}): bit-identical {}", describe(case),
                if self.graphs_on() { "with and without graphs" } else { "without graphs" }); }
            failed += usize::from(!differences.is_empty());
        }
        ensure!(failed == 0, "speculative and plain decode differ in {failed} of {} steps", cases.len());
        println!("qwen4 speculation check: attention plan {} rows", self.attention_plan.rows());
        Self::report_coverage("qwen4 speculation check", cases.len(), &gaps);
        Ok(gaps)
    }

    /// Require every native verify width at this census's 16-slot limit,
    /// plus the existing boundary and partial-acceptance cases. No optional gaps.
    pub(in super::super) fn check_mtp_census(&self, tokens: &[u32]) -> Result<usize> {
        ensure!(self.graphs_on() && self.bucketed && self.weights.mtp.is_some() && self.has_sparks(),
            "native MTP census needs live Spark graphs");
        let (mut cases, missing) = self.speculation_cases(tokens.len(), false);
        ensure!(missing.is_empty(), "MTP census cannot fit boundary cases {missing:?}");
        let packed = width_cases().filter(|case| case.rows() > 1 && case.members.len() <= self.slots).collect::<Vec<_>>();
        ensure!(packed.iter().map(Case::rows).eq(2..=self.decode_rows),
            "MTP census must exercise every packed verification width");
        cases.extend(packed);
        let counters = || -> Result<_> {
            let snapshot = crate::shared::decode_graph::device::snapshots().into_iter()
                .find(|s| s.device == self.gdn_banks[0].device.id).context("missing MTP graph counters")?;
            Ok(snapshot.cycles.values().fold((0, 0, 0), |(m, e, v), c|
                (m + c.misses, e + c.eager_runs, v + c.evictions)))
        };
        let before = counters()?;
        for case in &cases {
            ensure!(case.tokens() + case.members.len() <= tokens.len() && case.tokens() <= self.max_context
                && case.pages() <= self.pages, "MTP census cannot fit {case:?}");
            let differences = self.check_speculation_case(tokens, case, &|_, _| Ok(()))?;
            ensure!(differences.is_empty(), "MTP census {case:?} differs: {differences:?}");
        }
        crate::shared::spark_waves::healthy()?;
        ensure!(counters()? == before, "MTP replay introduced misses, eager fallback or evictions");
        Ok(cases.len())
    }

    fn graphs_on(&self) -> bool { self.use_graphs && self.graph_capture.get() }

    /// The arms that differ from plain decode without graphs. `committed` runs after each arm's commits.
    fn check_speculation_case(&self, tokens: &[u32], case: &Case, committed: &dyn Fn(Arm, &[Qwen4Placement]) -> Result<()>)
        -> Result<Vec<(Arm, String)>> {
        ensure!(self.bms.is_none() && self.weights.layers.len() == self.cfg.layers, "the Qwen speculation check needs all layers and no BMS cache");
        let mut allocator = Allocator::new(self.pages, self.slots, &self.cfg);
        // A different prompt each, so that a mixed-up row shows.
        let (mut placements, mut seqs) = (Vec::new(), Vec::new());
        for prompt in tokens.windows(case.prompt).take(case.members.len()) {
            let (mut placement, mut seq) = (allocator.admit(case.tokens())?, MtpSeq::default());
            for start in (0..case.prompt).step_by(self.prefill_rows) {
                let end = case.prompt.min(start + self.prefill_rows);
                self.prefill_device(&mut placement, &prompt[start..end], None, None, 1)?;
                if self.weights.mtp.is_some() {
                    speculate::prefill_chunk(self, &placement, start, &prompt[start..end], prompt.get(end).copied(), &mut seq)?;
                }
            }
            placements.push(placement);
            seqs.push(seq);
        }
        let inputs = (0..case.members.len()).map(|i| &tokens[i + case.prompt..][..DRAFTS + 2]).collect::<Vec<_>>();
        // Every arm starts from the same state, and no row that it has yet to write holds an earlier arm's or case's values.
        let (mut buffers, mut unwritten) = (Vec::new(), Vec::new());
        for placement in &placements {
            buffers.extend(self.snapshot_regions(usize::try_from(placement.slot)?));
            unwritten.extend(self.row_planes(placement, case.prompt..case.prompt + DRAFTS + 2)?.into_iter().map(|plane| plane.buffer));
        }
        let mut before = self.snapshot_device_buffers(&buffers)?;
        before.extend(unwritten.iter().map(|buffer| vec![UNWRITTEN; buffer.bytes]));
        buffers.extend(unwritten);
        let mut arms = vec![Arm { spec: false, graphs: false }, Arm { spec: true, graphs: false }];
        // The second run of a graphed arm replays what the first one captured.
        if self.graphs_on() { arms.extend([false, false, true, true].map(|spec| Arm { spec, graphs: true })); }
        let (mut reference, mut differences, mut last) = (None, Vec::new(), None);
        for arm in arms {
            self.restore_device_buffers(&buffers, &before)?;
            let replayed = self.graph_replays();
            let outcome = self.run_arm(arm, case, &inputs, placements.clone(), seqs.clone(), committed)
                .with_context(|| format!("Qwen speculation check, {arm}"))?;
            if last.replace(arm) == Some(arm) { self.ensure_replayed(&replayed).with_context(|| format!("Qwen speculation check, {arm}"))?; }
            match &reference {
                None => reference = Some(outcome),
                Some(reference) => differences.extend(difference(reference, &outcome).map(|found| (arm, found))),
            }
        }
        self.drain_state()?;
        Ok(differences)
    }

    fn run_arm(&self, arm: Arm, case: &Case, inputs: &[&[u32]], mut placements: Vec<Qwen4Placement>, mut seqs: Vec<MtpSeq>,
        committed: &dyn Fn(Arm, &[Qwen4Placement]) -> Result<()>) -> Result<Vec<Outcome>> {
        let mut logits = vec![Vec::new(); case.members.len()];
        // One step over `rows` of each listed sequence; keeps the first `kept` rows' logits.
        let step = |placements: &mut [Qwen4Placement], spec: bool, logits: &mut [Vec<Vec<f32>>],
            member: &dyn Fn(usize) -> Option<(std::ops::Range<usize>, usize)>| -> Result<()> {
            let mut groups = placements.iter_mut().enumerate()
                .filter_map(|(i, placement)| member(i).map(|(rows, _)| (placement, &inputs[i][rows]))).collect::<Vec<_>>();
            let head = if arm.graphs { self.verify_device(&mut groups, spec)? } else { self.verify_device_ungraphed(&mut groups, spec)? };
            let host = head.context("the Qwen speculation check needs logits")?.to_host(self.library)?;
            let mut rows = host.chunks_exact(self.cfg.vocab_size);
            for (i, logits) in logits.iter_mut().enumerate() {
                let Some((all, kept)) = member(i) else { continue };
                for row in 0..all.len() {
                    let values = rows.next().context("a Qwen step returned too few logits rows")?;
                    if row < kept { logits.push(values.to_vec()); }
                }
            }
            Ok(())
        };
        if arm.spec {
            let mtp = self.weights.mtp.is_some();
            if mtp {
                for (seq, input) in seqs.iter_mut().zip(inputs) { seq.close(input[0]); }
                let mut drafting = placements.iter().zip(&mut seqs).zip(&case.members)
                    .map(|((placement, seq), member)| DraftSeq { placement, seq, depth: member.rows - 1 }).collect::<Vec<_>>();
                speculate::draft(self, &mut drafting, &mut DraftTiming::default())?;
            }
            let before = placements.iter().map(|placement| (placement.len, placement.history.clone())).collect::<Vec<_>>();
            step(&mut placements, true, &mut logits, &|i| Some((0..case.members[i].rows, case.members[i].kept)))?;
            let mut first_row = 0;
            let mut verified = Vec::new();
            for (i, (placement, seq)) in placements.iter_mut().zip(&mut seqs).enumerate() {
                let (Member { rows, kept }, (start, history)) = (case.members[i], before[i].clone());
                verified.push(Verified { placement, seq, start, history, rows: &inputs[i][..rows], first_row,
                    kept: Some((kept, inputs[i][kept])), finished: false, neural: mtp });
                first_row += rows;
            }
            speculate::accept(self, &mut verified, true)?;
        } else {
            for row in 0..=DRAFTS {
                if case.members.iter().all(|member| member.kept <= row) { break; }
                step(&mut placements, false, &mut logits, &|i| (row < case.members[i].kept).then_some((row..row + 1, 1)))?;
            }
        }
        committed(arm, &placements)?;
        let planes = placements.iter().zip(&case.members).map(|(placement, member)| {
            let mut planes = self.state_planes(usize::try_from(placement.slot)?)?;
            planes.extend(self.row_planes(placement, case.prompt..case.prompt + member.kept)?);
            planes.sort_by_key(|plane| plane.layer);
            let bytes = self.snapshot_device_buffers(&planes.iter().map(|plane| plane.buffer).collect::<Vec<_>>())?;
            Ok(planes.into_iter().map(|plane| format!("layer {} {}, GPU {}", plane.layer, plane.what, plane.buffer.device_id)).zip(bytes).collect::<Vec<_>>())
        }).collect::<Result<Vec<_>>>()?;
        step(&mut placements, false, &mut logits, &|i| Some((case.members[i].kept..case.members[i].kept + 1, 1)))?;
        Ok(logits.into_iter().zip(planes).map(|(logits, planes)| Outcome { logits, planes }).collect())
    }

    /// The `rows` of `placement` in every target layer's caches, on every GPU. The MTP layer's cache only decides what it
    /// drafts and isn't among them.
    fn row_planes(&self, placement: &Qwen4Placement, rows: std::ops::Range<usize>) -> Result<Vec<Plane>> {
        let (layers, mut planes) = (self.weights.layers.len(), Vec::new());
        for (at, caches) in self.kv.iter().zip(&self.index).enumerate() {
            let (Some(kv), Some((pooled, _))) = caches else { continue };
            let mut add = |what: String, cache: &Dev<'a>, row: i64, bytes: usize| -> Result<()> {
                planes.push(Plane { layer: at % layers, what, buffer: Self::region(cache, usize::try_from(row)? * bytes, bytes) });
                Ok(())
            };
            for position in rows.clone() {
                let row = placement.record(position)?;
                add(format!("K/V record {position}"), kv, row, self.kv_width.record)?;
                let block = placement.pool_slot(position)?;
                if block >= 0 { add(format!("pooled key of block {}", position / BLOCK), pooled, block, INDEX_DIM_BYTES)?; }
            }
        }
        Ok(planes)
    }

    /// The recurrent state and the index tails in `slot`, on every GPU.
    fn state_planes(&self, slot: usize) -> Result<Vec<Plane>> {
        let mut planes = Vec::new();
        let layers = self.weights.layers.len();
        for (at, index) in self.index.iter().enumerate() {
            let Some((_, ordinal)) = index else { continue };
            let (layer, owner) = if self.half.is_some() { (at % layers, at / layers) } else { (at, self.state_map.layers[at].owner) };
            let tails = self.index_tails[owner].as_ref().context("full attention layer without index tails")?;
            planes.push(Plane { layer, what: "index tail".into(), buffer: tails.slot_region(*ordinal, slot) });
        }
        for (layer, home) in self.state_map.layers.iter().enumerate() {
            let Some(ordinal) = home.gdn_ordinal else { continue };
            let banks = if self.half.is_some() { &self.gdn_banks[..] } else { std::slice::from_ref(&self.gdn_banks[home.owner]) };
            for bank in banks {
                for (what, buffer) in ["GDN convolution state", "GDN recurrent state"].into_iter().zip(bank.slot_regions(ordinal, slot)) {
                    planes.push(Plane { layer, what: what.into(), buffer });
                }
            }
        }
        if let Some(ple) = &self.ple_state {
            let (layer, bytes) = (*self.cfg.ple_layers.first().context("PLE state without its layer")?, ple.buffer.bytes / self.slots);
            planes.push(Plane { layer, what: "PLE convolution state".into(), buffer: Self::region(ple, slot * bytes, bytes) });
        }
        Ok(planes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every changed value is found, with its place; equal outcomes have no difference.
    #[test]
    fn a_difference_names_the_first_plane_and_row() {
        let outcome = |plane: u8, value: f32| vec![
            Outcome { logits: vec![vec![1.0, 2.0]; 2], planes: vec![("layer 0 a".into(), vec![1]), ("layer 3 b".into(), vec![2])] },
            Outcome { logits: vec![vec![0.0, 2.0], vec![1.0, value]], planes: vec![("layer 0 a".into(), vec![1]), ("layer 3 b".into(), vec![plane])] }];
        assert_eq!(difference(&outcome(2, 2.0), &outcome(2, 2.0)), None);
        assert_eq!(difference(&outcome(2, 2.0), &outcome(3, 2.0)).unwrap(), "1 committed planes, first in sequence 1: layer 3 b");
        assert_eq!(difference(&outcome(2, 0.0), &outcome(2, -0.0)).unwrap(), "1 logits rows, first in sequence 1, row 1: 1 of 2 values");
        let mut short = outcome(2, 2.0);
        short[0].logits.pop();
        assert_eq!(difference(&outcome(2, 2.0), &short).unwrap(), "the arms kept different rows");
    }

    /// Each width once with at most 16 sequences; steps of more sequences are full, also while some have no draft.
    #[test]
    fn the_width_steps_cover_every_width() {
        let cases = width_cases().collect::<Vec<_>>();
        assert_eq!(cases.iter().map(Case::rows).collect::<Vec<_>>(), (1..=DECODE_ROWS).chain([DECODE_ROWS; 4]).collect::<Vec<_>>());
        assert!(cases[..DECODE_ROWS].iter().all(|case| case.members.len() <= SLOTS));
        assert!(cases.iter().flat_map(|case| &case.members)
            .all(|member| (1..=DRAFTS + 1).contains(&member.rows) && (1..=member.rows).contains(&member.kept)));
        assert_eq!(cases.last().unwrap().members.iter().filter(|member| member.rows == 1).count(), 62);
    }

    /// All of them run on one GPU, the steps of many sequences on the split too, whose stand-in keeps every transfer.
    #[test]
    fn the_width_steps_run() -> Result<()> {
        use cuteafd_core::GqaRowServingLayout::{Bf16, Fp8};
        let split = Some(crate::shared::experts::rtx::ExchangeDtype::Bf16);
        for (kv_format, link, skipped) in [(Bf16, None, 0), (Fp8, split, DECODE_ROWS)] {
            heads::tests::on_fixture(kv_format, link, true, true, DECODE_ROWS * UNIT_PAGES, DECODE_ROWS, |_, _, engine, _, _| {
                let tokens = (0..PAGE_ROWS + DRAFTS + DECODE_ROWS).map(|i| 1 + i as u32 % 7).collect::<Vec<_>>();
                let (cases, missing) = engine.speculation_cases(tokens.len(), true);
                assert!(width_cases().all(|case| cases.contains(&case)), "{missing:?}");
                for case in width_cases().skip(skipped) {
                    let differences = engine.check_speculation_case(&tokens, &case, &|_, _| Ok(()))?;
                    assert!(differences.is_empty(), "{case:?}: {differences:?}");
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    const SLOTS: usize = DECODE_ROWS / (DRAFTS + 1);

    /// Both placements on the CPU fixture, where nothing computes: equal arms everywhere, also while MTP drafts. Each
    /// committed plane that the speculative arm alone changes is named, and a rejected row isn't compared.
    #[test]
    fn the_check_reads_every_committed_plane_of_both_placements() -> Result<()> {
        use cuteafd_core::GqaRowServingLayout::{Bf16, Fp8};
        let split = Some(crate::shared::experts::rtx::ExchangeDtype::Bf16);
        for (kv_format, link, mtp) in [(Bf16, None, true), (Fp8, split, true), (Fp8, split, false)] {
            heads::tests::on_fixture(kv_format, link, mtp, true, SLOTS * 9 * UNIT_PAGES, SLOTS, |fixture, _, engine, _, _| {
                let tokens = (0..2200).map(|i| 1 + i % 7).collect::<Vec<u32>>();
                let (cases, missing) = engine.speculation_cases(tokens.len(), false);
                assert!(missing.is_empty());
                assert_eq!(cases.iter().map(Case::rows).max(), Some(DECODE_ROWS));
                for kept in 1..=DRAFTS + 1 { assert!(cases.iter().any(|case| case.members == [Member { rows: DRAFTS + 1, kept }])); }

                let case = Case { prompt: PAGE_ROWS - 2, members: vec![Member { rows: DRAFTS + 1, kept: 2 }] };
                let gpus = 1 + usize::from(link.is_some());
                // Two rows' records and one block's key; the index tail and two states of three layers; PLE.
                let count = gpus * (2 + 1 + 1 + 2 * 3) + 1;
                let planes = |placement: &Qwen4Placement, rows: std::ops::Range<usize>| -> Result<Vec<Plane>> {
                    let mut planes = engine.row_planes(placement, rows)?;
                    planes.extend(engine.state_planes(placement.slot as usize)?);
                    Ok(planes)
                };
                let change = |plane: &Plane| engine.restore_device_buffers(&[plane.buffer], &[vec![!UNWRITTEN; plane.buffer.bytes]]);
                for at in 0..count {
                    let name = RefCell::new(String::new());
                    let differences = engine.check_speculation_case(&tokens, &case, &|arm, placements| {
                        if !arm.spec { return Ok(()); }
                        let planes = planes(&placements[0], case.prompt..case.prompt + 2)?;
                        assert_eq!(planes.len(), count);
                        let rows = planes[..gpus * 3].iter().map(|plane| plane.buffer).collect::<Vec<_>>();
                        assert!(engine.snapshot_device_buffers(&rows)?.concat().iter().all(|&byte| byte == UNWRITTEN), "an earlier arm's rows are left");
                        *name.borrow_mut() = format!("layer {} {}, GPU {}", planes[at].layer, planes[at].what, planes[at].buffer.device_id);
                        change(&planes[at])
                    })?;
                    assert_eq!(differences, [(Arm { spec: true, graphs: false },
                        format!("1 committed planes, first in sequence 0: {}", name.into_inner()))]);
                }
                let rejected = engine.check_speculation_case(&tokens, &case, &|arm, placements| if arm.spec {
                    engine.row_planes(&placements[0], case.prompt + 2..case.prompt + 4)?.iter().try_for_each(change) } else { Ok(()) })?;
                assert!(rejected.is_empty(), "{rejected:?}");

                // Whatever is left out has to be named: graphs, MTP, and steps that don't fit.
                let gaps = |count: usize| -> Result<(bool, bool, usize)> {
                    let gaps = engine.check_speculation(&tokens[..count], false)?;
                    let named = |text: &str| gaps.iter().filter(|gap| gap.contains(text)).count();
                    Ok((named("graphs are off") == 1, named("MTP isn't loaded") == 1, named("needs")))
                };
                assert!(gaps(60).is_err(), "a check without a step must fail");
                assert_eq!(gaps(68)?, (true, !mtp, cases.len() - 4));
                fixture.configure_capture_nodes(engine.library, 8)?;
                engine.configure_graph_cache()?;
                engine.warm_decode_graphs(SLOTS, true)?;
                // The stand-in's host sums make many long prompts slow: too few tokens for the last two, or, with the short
                // prefill chunks of MTP and two GPUs, whose transfers it all keeps, for any.
                let (tokens, missing) = if mtp && link.is_some() { (300, 6) } else { (2060, 2) };
                assert_eq!(gaps(tokens)?, (false, !mtp, missing));
                Ok(())
            })?;
        }
        Ok(())
    }
}
