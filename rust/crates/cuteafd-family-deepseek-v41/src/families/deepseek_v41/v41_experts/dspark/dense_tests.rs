//! What an EXL3 drafter allocates is what the planner charges, for both published quants.
use super::{DsparkAttentionWave, DsparkRouter, DsparkSharedFfn, DsparkWeights, HcSublayer};
use crate::shared::memory::{DeviceAllocation, Tag};
use anyhow::Result;
use cuteafd_loader_deepseek::placement::families::deepseek_v41::{self, owners::{draft_capacity, NativePrograms},
    resident::{exl3_draft_expert_bytes, Fp8Head}, DraftInventory};
use cuteafd_loader_placement::{plan::testing::{write_v41_exl3_hub, V41_EXL3_MAX, V41_EXL3_MIN}, read_official_v41_catalog};

fn by_card(inventory: &DraftInventory) -> [u64; 2] {
    [0u8, 1].map(|gpu| inventory.runtime.iter().filter(|demand| demand.gpu == gpu).map(|demand| demand.bytes).sum())
}

#[test]
fn exl3_drafter_owns_what_the_planner_charges() -> Result<()> {
    let (_directory, fixture) = crate::shared::memory::cpu_stream_fixture()?;
    let library = fixture.load()?;
    fixture.configure_device_identity(&library, 188, 12, 0, "fixture")?;
    let root = library.artifact_root();
    for (layout, intermediate) in [("rtx-tp1", 2304), ("rtx-tp2", 1152)] {
        super::super::exl3_tests::write_package(&root.join("exl3/exl3-v41_dspark-k34-mul1").join(layout), [3, 4], 128, 3, intermediate)?;
    }
    // Every matrix of these checkpoints is EXL3, so no FP8 program is priced.
    let manifest = serde_json::json!({});
    let width = cuteafd_core::MAX_DSPARK_PROPOSALS;
    let mut differing = Vec::new();
    use cuteafd_loader_deepseek::serving_capacity::v41_routes::Precision;
    use crate::families::deepseek_v41::v41_core_matrix::{dense_prefill, set_dense_prefill};

    struct RestoreDensePrefill(Precision);
    impl Drop for RestoreDensePrefill {
        fn drop(&mut self) { set_dense_prefill(self.0); }
    }
    let _restore = RestoreDensePrefill(dense_prefill());
    for (quant, precision) in [V41_EXL3_MIN, V41_EXL3_MAX].into_iter()
        .flat_map(|quant| [(quant, Precision::A8), (quant, Precision::A16)]) {
        set_dense_prefill(precision);
        let home = tempfile::tempdir()?;
        let catalog = read_official_v41_catalog(&write_v41_exl3_hub(home.path(), quant))?;
        for (context, decode_rows, requests, lanes) in [(2048u32, 64u32, 16u32, 1u8), (4096, 128, 64, 2)] {
            let case = format!("{precision:?} {} context {context} C{requests} lanes {lanes}", quant.name);
            let _server = crate::families::deepseek_v41::graph_policy::server_rows_for_test(decode_rows);
            let programs = NativePrograms::new(&manifest, 188)?.with_core(catalog.exl3_core(), true, decode_rows.into())?
                .with_prefill_precision(precision);
            let capacity = draft_capacity(requests.into(), lanes.into(), width as u64)?;
            let arenas = deepseek_v41::exl3_draft_arenas(&catalog, &root.join("V41_FP8_AOT.json"), capacity, true)?;
            let (rows, decode, concurrency, wide) = (u64::from(context), u64::from(decode_rows), u64::from(requests), width as u64);
            let charged = |demands: Vec<cuteafd_loader_placement::placement::Demand>| [0u8, 1].map(|gpu|
                demands.iter().filter(|demand| demand.gpu == gpu).map(|demand| demand.bytes).sum::<u64>());

            let mut compare = |layout: &str, owned: [u64; 2], charged: [u64; 2]| if owned != charged {
                differing.push(format!("{case}, {layout}: owns {owned:?}, plan charges {charged:?}, difference {:?}",
                    [0, 1].map(|gpu| owned[gpu] as i64 - charged[gpu] as i64)));
            };
            let one = DsparkWeights::single_inventory(&library, &catalog, context, decode_rows, requests, lanes, width)?;
            compare("one RTX", by_card(&one), charged(programs.dspark_over(&arenas.whole, rows, decode, concurrency,
                lanes.into(), wide, 1, Fp8Head::Exl3)?));
            let pair = |tp2| DsparkWeights::distributed_inventory(&library, &catalog, context, decode_rows, requests, lanes, width,
                tp2, 64640, 0);
            compare("two RTX, whole experts", by_card(&pair(false)?), charged(programs.dspark_over(&arenas.whole, rows, decode,
                concurrency, lanes.into(), wide, 2, Fp8Head::Exl3)?));
            let split = pair(true)?;
            compare("two RTX, split experts", by_card(&split), charged(programs.dspark_tp2_over(arenas, rows, decode, concurrency,
                lanes.into(), wide, Fp8Head::Exl3)?));

            let dense = deepseek_v41::weight_layout::draft_layout(&catalog)?.bytes() as u64;
            let experts = |world, rank| exl3_draft_expert_bytes(&catalog, world, rank).unwrap();
            compare("one RTX weights", [one.resident, 0], [dense + experts(1, 0), 0]);
            compare("split weights", [split.peer_half, split.resident], [experts(2, 0), dense + experts(2, 1)]);
        }
    }
    assert!(differing.is_empty(), "{}", differing.join("\n"));
    Ok(())
}

/// Every non-routed-expert owner of a [`super::DsparkChain`]: shared EXL3 scratch, three stages'
/// attention waves, mHC sublayers, routers, and shared FFNs, plus the seed-token buffer.
/// Paired with a [`super::DsparkTerminal`] or [`super::DistributedDsparkTerminal`], its live ledger
/// bytes equal `NativePrograms::dspark_over(&[], ...)` (`"dSpark request lanes"`) exactly.
pub(in crate::families::deepseek_v41) struct ChainDense<'w, 'a> {
    weights: &'w DsparkWeights<'a>,
    _shared: Option<std::rc::Rc<crate::families::deepseek_v41::v41_core_matrix::CoreScratch<'a>>>,
    stages: Vec<(
        DsparkAttentionWave<'w, 'a>,
        HcSublayer<'w, 'a>,
        HcSublayer<'w, 'a>,
        DsparkRouter<'w, 'a>,
        DsparkSharedFfn<'w, 'a>,
    )>,
    _tokens: DeviceAllocation<'a>,
}

impl ChainDense<'_, '_> {
    /// Run every EXL3 matrix of all three stages at `requests * width` rows over the chain's shared
    /// scratch and stream. Returns the rows launched.
    pub(in crate::families::deepseek_v41) fn run_matrices(&mut self, requests: u32) -> Result<u32> {
        let rows = requests * self.weights.draft_width as u32;
        let stream = self.weights.standalone.get()?.raw;
        self.stages[0].0.begin(stream);
        for (attention, _, _, _, ffn) in &mut self.stages {
            attention.run_matrices(rows, stream)?;
            // SAFETY: for the mock library, which launches nothing.
            unsafe { ffn.enqueue(attention.input(), attention.output_storage(), rows, stream)?; }
        }
        Ok(rows)
    }
}

impl<'library> DsparkWeights<'library> {
    /// Build every non-routed-expert owner of a draft chain of `requests` members through the
    /// production constructors, sharing one [`CoreScratch`].
    pub(in crate::families::deepseek_v41) fn chain_dense(&self, requests: u32) -> Result<ChainDense<'_, 'library>> {
        let shared = self.chain_scratch(requests)?;
        let capacity = DsparkAttentionWave::projection_capacity_with_width(requests, self.draft_width)?;
        let mut stages = Vec::with_capacity(3);
        for stage in 0..3 {
            stages.push((
                self.attention_wave(stage, requests, shared.as_ref(), self.shape().attention_wave_bytes(requests)?)?,
                self.hc_sublayer(stage, true, capacity as usize, HcSublayer::device_bytes(capacity as usize)?)?,
                self.hc_sublayer(stage, false, capacity as usize, HcSublayer::device_bytes(capacity as usize)?)?,
                self.router(stage, capacity as usize, DsparkRouter::device_bytes(capacity as usize)?)?,
                self.shared_ffn(stage, capacity, shared.as_ref(), self.shape().shared_ffn_bytes(capacity)?)?,
            ));
        }
        let tokens = DeviceAllocation::new(self.library, requests as usize * 4, Tag::drafter_workspace("v41/draft-chain"))?;
        Ok(ChainDense { weights: self, _shared: shared, stages, _tokens: tokens })
    }
}
