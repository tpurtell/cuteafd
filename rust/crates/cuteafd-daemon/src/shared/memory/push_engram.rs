//! Coordinator-side Remote Engram fill route selection, SparkNest host-arena push driver,
//! and M2c coordinator `RDMA_WRITE` fallback orchestration (Decision #163).
//!
//! - Pushable SparkNest checkpoints (`select_engram_fill_route == SparkNestPush`): builds
//!   the checked host-arena push plan (`build_engram_host_push_plan`) and drives all passes
//!   sequentially across Spark ranks (`Interleaved` for pre-interleaved checkpoints; `Weights`
//!   then `Scales` for OG non-strided FP8/NVFP4 checkpoints). Fails closed on any pass abort
//!   so partial arenas are never published.
//! - Non-pushable checkpoints (local disk / HF / non-SparkNest): seamlessly retains M2c's
//!   `fill_spark_engram` coordinator one-sided `RDMA_WRITE` route.

use anyhow::{Context, Result, bail, ensure};
use cuteafd_core::push_outcome::Outcome;
use cuteafd_core::remote_arena::EngramColumnMap;
use cuteafd_loader::push_load::builder::{
    EngramFillRoute, EngramHostPushPlan, EngramLayerSource, EngramPushPass, EngramPushPassKind,
    build_engram_host_push_plan, select_engram_fill_route,
};
#[cfg(test)]
use cuteafd_loader::push_load::builder::select_engram_fill_route_with;
use cuteafd_loader::push_load::{PushClient, PushGroup, proto::RankSpec};
use cuteafd_loader::{EngramEncoding, EngramTable, OfficialV41Catalog};
use cuteafd_transport::remote_arena::{
    EngramFillReport, RegisteredHostBuffer, RemoteArenaBackend, SparkRankFillTarget,
    fill_spark_engram,
};
use cuteafd_transport::worker_selection::push::Offer;
use std::path::Path;
#[cfg(test)]
use std::path::PathBuf;
use std::time::Duration;

/// Coordinator plan for filling Spark-resident Remote Engram arenas across `world` ranks.
#[derive(Debug)]
pub(crate) struct EngramFillCoordinatorPlan {
    pub route: EngramFillRoute,
    pub column_map: EngramColumnMap,
    pub push_plan: Option<EngramHostPushPlan>,
}

impl EngramFillCoordinatorPlan {
    /// Plans Remote Engram fill for a V4.1 checkpoint across `world` Spark ranks using live
    /// SparkNest namespace and shard xattr discovery.
    pub(crate) fn for_v41(
        snapshot: &Path,
        catalog: &OfficialV41Catalog,
        world: usize,
    ) -> Result<Self> {
        let layers = EngramLayerSource::from_v41_catalog(catalog)
            .context("extract V4.1 Engram layer sources for Spark fill")?;
        ensure!(!layers.is_empty(), "V4.1 checkpoint has zero Engram layers");
        let column_map = EngramColumnMap::for_v41(layers[0].encoding().row_bytes(), world)?;
        let route = select_engram_fill_route(snapshot, &layers)
            .context("select V4.1 Remote Engram fill route")?;
        Self::from_route(route, column_map, &layers)
    }

    /// Injectable variant for deterministic CPU tests with synthetic namespaces and column maps.
    #[cfg(test)]
    pub(crate) fn with_route_probe(
        snapshot: &Path,
        column_map: EngramColumnMap,
        layers: &[EngramLayerSource],
        namespace: std::io::Result<(PathBuf, String)>,
        is_push_shard: impl FnMut(&Path) -> bool,
    ) -> Result<Self> {
        let route = select_engram_fill_route_with(snapshot, layers, namespace, is_push_shard)
            .context("select Remote Engram fill route")?;
        Self::from_route(route, column_map, layers)
    }

    fn from_route(
        route: EngramFillRoute,
        column_map: EngramColumnMap,
        layers: &[EngramLayerSource],
    ) -> Result<Self> {
        let push_plan = match &route {
            EngramFillRoute::SparkNestPush { mount, .. } => Some(
                build_engram_host_push_plan(mount, &column_map, layers)
                    .context("build SparkNest Remote Engram host-arena push plan")?,
            ),
            EngramFillRoute::CoordinatorRdmaWrite { reason } => {
                tracing::info!(
                    %reason,
                    ranks = column_map.num_ranks(),
                    row_bytes = column_map.row_bytes(),
                    "Remote Engram selected coordinator RDMA_WRITE fill route"
                );
                None
            }
        };
        Ok(Self {
            route,
            column_map,
            push_plan,
        })
    }

    pub(crate) fn uses_sparknest_push(&self) -> bool {
        self.push_plan.is_some()
    }

    pub(crate) fn push_plan(&self) -> Result<&EngramHostPushPlan> {
        self.push_plan
            .as_ref()
            .context("Remote Engram fill plan selected coordinator RDMA_WRITE, not SparkNest push")
    }
}

/// Summary of a completed SparkNest host-arena push fill across all passes and Spark ranks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct EngramHostPushReport {
    pub encoding: EngramEncoding,
    pub interleaved: bool,
    pub passes_committed: Vec<EngramPushPassKind>,
    pub total_bytes: u64,
    pub per_rank_bytes: Vec<u64>,
}

/// Unified outcome of [`execute_engram_fill`], distinguishing SparkNest host-push from M2c
/// coordinator one-sided `RDMA_WRITE` fallback.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum EngramFillExecutionReport {
    SparkNestPush(EngramHostPushReport),
    CoordinatorRdmaWrite {
        reason: String,
        report: EngramFillReport,
    },
}

/// Validates per-rank host-arena offers for one Engram push pass and opens the hub [`PushGroup`].
pub(crate) fn prepare_pass(
    client: &PushClient,
    pass: &EngramPushPass,
    expected_arena_bytes: u64,
    world: usize,
    offers: &[Offer],
) -> Result<PushGroup> {
    ensure!(
        world > 0 && offers.len() == world,
        "Remote Engram host-push offer count {} differs from Spark world {world}",
        offers.len()
    );
    let mut specs = Vec::with_capacity(world);
    for (rank, offer) in offers.iter().enumerate() {
        ensure!(
            offer.rank == rank,
            "Remote Engram host-push offer rank {} differs from expected rank {rank}",
            offer.rank
        );
        ensure!(
            offer.arena_bytes == expected_arena_bytes,
            "Remote Engram host-push rank {rank} arena {} B differs from planned {expected_arena_bytes} B",
            offer.arena_bytes
        );
        ensure!(
            offer.placement.is_empty(),
            "Remote Engram host-push rank {rank} must not carry routed-expert placement slices"
        );
        specs.push(RankSpec {
            rank: u32::try_from(offer.rank)?,
            host: offer.host.clone(),
            arena_bytes: offer.arena_bytes,
        });
    }
    client
        .create(specs, &pass.plan.plan)
        .with_context(|| format!("create SparkNest push group for Remote Engram {:?} pass", pass.kind))
}

/// Drives every SparkNest host-arena push pass in `plan` (`[Interleaved]` or `[Weights, Scales]`)
/// sequentially across all `world` Spark ranks, failing closed immediately if any pass declines
/// or aborts so partial arenas are never published.
pub(crate) fn drive_spark_host_push(
    client: &PushClient,
    plan: &EngramHostPushPlan,
    world: usize,
    mut run_pass: impl FnMut(
        EngramPushPassKind,
        &mut dyn FnMut(&[Offer]) -> Result<PushGroup>,
    ) -> Result<Outcome>,
) -> Result<EngramHostPushReport> {
    ensure!(
        !plan.passes.is_empty(),
        "Remote Engram host-push plan has zero passes"
    );
    let mut passes_committed = Vec::with_capacity(plan.passes.len());
    for (idx, pass) in plan.passes.iter().enumerate() {
        let outcome = run_pass(pass.kind, &mut |offers| {
            prepare_pass(client, pass, plan.per_rank_arena_bytes, world, offers)
        })
        .with_context(|| {
            format!(
                "Remote Engram host-push pass {}/{} ({:?}) transport error",
                idx + 1,
                plan.passes.len(),
                pass.kind
            )
        })?;
        match outcome {
            Outcome::Committed { group, ranks } => {
                ensure!(
                    ranks == world,
                    "Remote Engram host-push {:?} pass committed {ranks} ranks, expected {world}",
                    pass.kind
                );
                tracing::info!(
                    group,
                    pass = idx + 1,
                    total_passes = plan.passes.len(),
                    kind = ?pass.kind,
                    ranks,
                    "Remote Engram SparkNest host-arena push pass committed"
                );
                passes_committed.push(pass.kind);
            }
            Outcome::Fallback { group, failures } => {
                let summary = failures
                    .iter()
                    .map(|(rank, reason)| match rank {
                        Some(r) => format!("rank {r}: {reason}"),
                        None => reason.clone(),
                    })
                    .collect::<Vec<_>>()
                    .join("; ");
                bail!(
                    "Remote Engram SparkNest host-push pass {}/{} ({:?}, group={group:?}) failed/aborted; refusing partial publication: {summary}",
                    idx + 1,
                    plan.passes.len(),
                    pass.kind
                );
            }
        }
    }
    let per_rank_bytes = (0..world).map(|r| plan.rank_total_bytes(r)).collect();
    Ok(EngramHostPushReport {
        encoding: plan.encoding,
        interleaved: plan.interleaved,
        passes_committed,
        total_bytes: plan.total_bytes(),
        per_rank_bytes,
    })
}

/// Production Remote Engram fill dispatcher:
/// - Executes SparkNest host-arena push (`drive_spark_host_push`) when `plan` selected
///   `EngramFillRoute::SparkNestPush`, publishing only after every pass commits.
/// - Retains M2c's coordinator one-sided `RDMA_WRITE` fill (`fill_spark_engram`) when `plan`
///   selected `EngramFillRoute::CoordinatorRdmaWrite` (non-SparkNest / local disk / HF snapshots).
#[allow(clippy::too_many_arguments)]
pub(crate) fn execute_engram_fill<B: RemoteArenaBackend>(
    plan: &EngramFillCoordinatorPlan,
    push_client: &PushClient,
    run_push_pass: impl FnMut(
        EngramPushPassKind,
        &mut dyn FnMut(&[Offer]) -> Result<PushGroup>,
    ) -> Result<Outcome>,
    tables: &[&EngramTable],
    rdma_targets: &mut [SparkRankFillTarget<'_, B>],
    rdma_staging: Option<&mut RegisteredHostBuffer>,
    rdma_timeout: Duration,
) -> Result<EngramFillExecutionReport> {
    match &plan.route {
        EngramFillRoute::SparkNestPush { .. } => {
            let push_plan = plan.push_plan()?;
            let report = drive_spark_host_push(
                push_client,
                push_plan,
                plan.column_map.num_ranks(),
                run_push_pass,
            )?;
            Ok(EngramFillExecutionReport::SparkNestPush(report))
        }
        EngramFillRoute::CoordinatorRdmaWrite { reason } => {
            let rdma_staging = rdma_staging.with_context(|| {
                format!(
                    "Remote Engram selected coordinator RDMA_WRITE fallback ({reason}), but no registered host staging buffer is attached"
                )
            })?;
            ensure!(
                rdma_targets.len() == plan.column_map.num_ranks(),
                "Remote Engram selected coordinator RDMA_WRITE fallback ({reason}), but only {} of {} ENGRAM_FILL RDMA rank targets are attached",
                rdma_targets.len(),
                plan.column_map.num_ranks()
            );
            let report = fill_spark_engram(
                tables,
                &plan.column_map,
                rdma_targets,
                rdma_staging,
                rdma_timeout,
            )
            .context("Remote Engram coordinator RDMA_WRITE fallback fill failed")?;
            Ok(EngramFillExecutionReport::CoordinatorRdmaWrite {
                reason: reason.clone(),
                report,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::experts::service::push::{
        PublishedRemoteEngramArena, receive_remote_engram_host_arena_passes,
    };
    use crate::shared::memory::push_host_arena::HostArenaBacking;
    use cuteafd_core::DType;
    use cuteafd_core::remote_arena::{ENGRAM_FP8_ROW_BYTES, REMOTE_ARENA_THP_BYTES};
    use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
    use cuteafd_ffi::remote_arena::{
        CUTEAFD_REMOTE_ARENA_OP_WRITE, CUTEAFD_REMOTE_ARENA_WC_SUCCESS, CuteafdRemoteArenaOp,
        CuteafdRemoteArenaWc, RemoteArenaAccess, RemoteArenaOpcode,
    };
    use cuteafd_loader::push_load::{
        Listener,
        proto::{Event, Request},
        slot,
    };
    use cuteafd_loader::{MappedTable, RowFormat};
    use cuteafd_transport::remote_arena::{
        ArenaRegistrar, BackendPostError, EngineConfig, RegisteredMr, RemoteArenaEngine,
        RemoteArenaError,
    };
    use cuteafd_transport::worker_selection::push::coordinate_outcome;
    use std::collections::{HashMap, VecDeque};
    use std::fs::File;
    use std::net::{TcpListener, TcpStream};
    use std::os::unix::fs::FileExt;
    use std::sync::{Arc, Mutex};

    fn control_pair() -> Result<(TcpStream, TcpStream)> {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let client = TcpStream::connect(listener.local_addr()?)?;
        let (worker, _) = listener.accept()?;
        for stream in [&client, &worker] {
            stream.set_read_timeout(Some(Duration::from_secs(10)))?;
            stream.set_write_timeout(Some(Duration::from_secs(10)))?;
        }
        Ok((client, worker))
    }

    /// Fake SparkNest push hub serving `expected_passes` sequential multi-rank groups over
    /// real UNIX sockets + `memfd` rings. If `abort_on_pass == Some(pass_idx)`, injects a
    /// malformed/truncated pass (sends `Done` early on rank 0 without data) so the real
    /// worker coverage check rejects and triggers a whole-group abort + drain!
    fn spawn_fake_hub(
        socket: String,
        mount: PathBuf,
        expected_passes: usize,
        abort_on_pass: Option<usize>,
    ) -> Result<std::thread::JoinHandle<Result<()>>> {
        let listener = Listener::bind(&socket)?;
        Ok(std::thread::spawn(move || -> Result<()> {
            for pass_idx in 0..expected_passes {
                // 1. Coordinator connects and sends Create -> Patterns -> Entries -> Start.
                let coord = crate::shared::memory::push_testing::accept_within(
                    &listener,
                    &socket,
                    Duration::from_secs(10),
                )?;
                coord.set_timeout(Some(Duration::from_secs(5)))?;
                let (req, _) = coord.next_request()?.context("hub missing Create")?;
                let Request::Create { ranks, mut files, .. } = req else {
                    bail!("hub expected Create, got {req:?}");
                };
                let world = ranks.len();
                let group = 100u64 + pass_idx as u64;
                let token = 1000u64 + pass_idx as u64;
                coord.send_event(&Event::Created { group, token })?;

                // Accept rank Joins concurrently while the coordinator finishes uploading
                // Files/Patterns/Entries and waits for all ranks to join before sending Start.
                struct JoinedRank {
                    conn: cuteafd_loader::push_load::Conn,
                    ring: File,
                    slots: usize,
                    slot_bytes: usize,
                }
                let mut patterns = Vec::new();
                let mut entries = Vec::new();
                let joined: HashMap<u32, JoinedRank> = std::thread::scope(|scope| -> Result<_> {
                    let joins = scope.spawn(|| -> Result<HashMap<u32, JoinedRank>> {
                        let mut map = HashMap::new();
                        while map.len() < world {
                            let conn = crate::shared::memory::push_testing::accept_within(
                                &listener,
                                &socket,
                                Duration::from_secs(10),
                            )?;
                            conn.set_timeout(Some(Duration::from_secs(5)))?;
                            let (req, fd) = conn.next_request()?.context("hub missing Join")?;
                            let Request::Join {
                                rank,
                                slots,
                                slot_bytes,
                                ..
                            } = req
                            else {
                                bail!("hub expected Join, got {req:?}");
                            };
                            conn.send_event(&Event::Joined)?;
                            map.insert(
                                rank,
                                JoinedRank {
                                    conn,
                                    ring: File::from(fd.context("rank Join missing ring fd")?),
                                    slots: slots as usize,
                                    slot_bytes: slot_bytes as usize,
                                },
                            );
                        }
                        Ok(map)
                    });
                    loop {
                        let (req, _) = coord.next_request()?.context("hub missing plan/Start")?;
                        match req {
                            Request::Files(more) => files.extend(more),
                            Request::Patterns(p) => patterns.extend(p),
                            Request::Entries(e) => entries.extend(e),
                            Request::Start => break,
                            other => bail!("hub unexpected coordinator request {other:?}"),
                        }
                    }
                    joins.join().expect("join thread panicked")
                })?;
                coord.send_event(&Event::Planned(Default::default()))?;

                // 3. Deliver each rank's planned fragments (or inject early Done on abort_on_pass).
                let truncate_rank0 = abort_on_pass == Some(pass_idx);
                for rank in 0..world as u32 {
                    let jr = joined.get(&rank).context("missing joined rank")?;
                    if !(truncate_rank0 && rank == 0) {
                        let mut packer = slot::Packer::new(vec![0u8; jr.slot_bytes]);
                        let mut slot_payloads = Vec::new();
                        for entry in entries.iter().filter(|e| e.rank == rank) {
                            let source = std::fs::read(mount.join(&files[entry.file as usize]))?;
                            let pattern = &patterns[entry.pattern as usize];
                            for (src, dst) in pattern.runs() {
                                let mut data = &source[(entry.src_base + src) as usize
                                    ..(entry.src_base + src + u64::from(pattern.run)) as usize];
                                let mut offset = entry.dst_base + dst;
                                while !data.is_empty() {
                                    let n = packer.push(offset, data);
                                    if n == 0 {
                                        slot_payloads.push(packer.finish().0);
                                        packer = slot::Packer::new(vec![0u8; jr.slot_bytes]);
                                        continue;
                                    }
                                    offset += n as u64;
                                    data = &data[n..];
                                }
                            }
                        }
                        if !packer.is_empty() {
                            slot_payloads.push(packer.finish().0);
                        }
                        for (i, payload) in slot_payloads.into_iter().enumerate() {
                            let idx = i % jr.slots;
                            jr.ring
                                .write_all_at(&payload, idx as u64 * jr.slot_bytes as u64)?;
                            jr.conn.send_event(&Event::Filled {
                                slot: idx as u32,
                                len: payload.len() as u32,
                            })?;
                            let (rel, _) =
                                jr.conn.next_request()?.context("hub missing Release")?;
                            ensure!(
                                matches!(rel, Request::Release { slot } if slot == idx as u32),
                                "unexpected release {rel:?}"
                            );
                        }
                    }
                    jr.conn.send_event(&Event::Done)?;
                }
                let _ = coord.send_event(&Event::Done);
            }
            Ok(())
        }))
    }

    struct InMemRegistrar {
        next_region: Mutex<u32>,
        regions: Mutex<HashMap<u32, (usize, usize)>>,
    }
    impl InMemRegistrar {
        fn new() -> Self {
            Self {
                next_region: Mutex::new(1),
                regions: Mutex::new(HashMap::new()),
            }
        }
    }
    impl ArenaRegistrar for InMemRegistrar {
        unsafe fn register_host(
            &self,
            ptr: *mut std::ffi::c_void,
            bytes: usize,
            access: RemoteArenaAccess,
            _iova_zero: bool,
        ) -> std::result::Result<RegisteredMr, RemoteArenaError> {
            let mut next = self.next_region.lock().unwrap();
            let id = *next;
            *next += 1;
            self.regions.lock().unwrap().insert(id, (ptr as usize, bytes));
            Ok(RegisteredMr {
                region: id,
                lkey: id * 10 + 1,
                rkey: id * 10 + 2,
                access,
            })
        }
        fn deregister(&self, region: u32) -> std::result::Result<(), RemoteArenaError> {
            self.regions.lock().unwrap().remove(&region);
            Ok(())
        }
    }

    struct InMemWriteBackend {
        registrar: Arc<InMemRegistrar>,
        arena: Arc<Mutex<Vec<u8>>>,
        cq: VecDeque<CuteafdRemoteArenaWc>,
    }
    impl RemoteArenaBackend for InMemWriteBackend {
        fn num_qps(&self) -> usize {
            1
        }
        fn qp_nums(&self) -> Vec<u32> {
            vec![1]
        }
        fn window_per_qp(&self) -> usize {
            64
        }
        fn max_msg_sz(&self) -> u32 {
            REMOTE_ARENA_THP_BYTES as u32
        }
        fn post(
            &mut self,
            qp_idx: usize,
            opcode: RemoteArenaOpcode,
            ops: &[CuteafdRemoteArenaOp],
        ) -> std::result::Result<u32, BackendPostError> {
            assert_eq!(qp_idx, 0);
            assert_eq!(opcode, RemoteArenaOpcode::Write);
            let regions = self.registrar.regions.lock().unwrap();
            let mut arena = self.arena.lock().unwrap();
            for (i, op) in ops.iter().enumerate() {
                let &(base, len) = regions.get(&op.local_region).expect("registered staging");
                let local_off = op.local_offset as usize;
                let n = op.bytes as usize;
                assert!(local_off + n <= len);
                // SAFETY: staging buffer stays live for the duration of `fill_spark_engram`.
                let src = unsafe { std::slice::from_raw_parts((base + local_off) as *const u8, n) };
                let dst_off = op.remote_offset as usize;
                arena[dst_off..dst_off + n].copy_from_slice(src);
                if i + 1 == ops.len() {
                    self.cq.push_back(CuteafdRemoteArenaWc {
                        wr_id: op.wr_id,
                        status: CUTEAFD_REMOTE_ARENA_WC_SUCCESS,
                        opcode: CUTEAFD_REMOTE_ARENA_OP_WRITE,
                        qp_num: 1,
                        vendor_err: 0,
                    });
                }
            }
            Ok(ops.len() as u32)
        }
        fn poll(
            &mut self,
            out: &mut [CuteafdRemoteArenaWc],
        ) -> std::result::Result<usize, RemoteArenaError> {
            let mut n = 0;
            while n < out.len() {
                if let Some(wc) = self.cq.pop_front() {
                    out[n] = wc;
                    n += 1;
                } else {
                    break;
                }
            }
            Ok(n)
        }
        fn drain_qp(
            &mut self,
            _qp_idx: usize,
            _drain_wr_id: u64,
        ) -> std::result::Result<(), RemoteArenaError> {
            Ok(())
        }
        fn destroy_set(&mut self) -> std::result::Result<(), RemoteArenaError> {
            Ok(())
        }
    }

    fn build_synthetic_tables(
        dir: &Path,
        layer_cols: &[&[u64]],
        encoding: EngramEncoding,
        interleaved: bool,
    ) -> Result<(Vec<EngramTable>, Vec<EngramLayerSource>)> {
        let mut tables = Vec::new();
        let mut sources = Vec::new();
        let row_bytes = encoding.row_bytes();
        let w_bytes = encoding.weight_bytes();
        let s_bytes = encoding.scale_bytes();
        let (w_dtype, s_dtype) = match encoding {
            EngramEncoding::Fp8 => (DType::F8E4M3, DType::F8E8M0),
            EngramEncoding::Nvfp4 => (DType::U8, DType::F8E4M3),
        };
        for (layer, cols) in layer_cols.iter().enumerate() {
            let rows: u64 = cols.iter().copied().sum();
            if interleaved {
                let p = dir.join(format!("l{layer}_strided.bin"));
                let raw: Vec<u8> = (0..rows as usize * row_bytes)
                    .map(|i| ((layer * 53 + i * 19 + 7) % 251) as u8)
                    .collect();
                std::fs::write(&p, &raw)?;
                // SAFETY: immutable temp file lives through this test.
                let mt = unsafe {
                    MappedTable::single(&p, 0, rows, RowFormat::of(DType::U8, row_bytes)?)?
                };
                let table = EngramTable::new_strided(mt)?;
                sources.push(EngramLayerSource::from_engram_table(&table));
                tables.push(table);
            } else {
                let wp = dir.join(format!("{encoding:?}_l{layer}_w.bin"));
                let sp = dir.join(format!("{encoding:?}_l{layer}_s.bin"));
                let w: Vec<u8> = (0..rows as usize * w_bytes)
                    .map(|i| ((layer * 71 + i * 29 + 3) % 251) as u8)
                    .collect();
                let s: Vec<u8> = (0..rows as usize * s_bytes)
                    .map(|i| ((layer * 43 + i * 17 + 11) % 241) as u8)
                    .collect();
                std::fs::write(&wp, &w)?;
                std::fs::write(&sp, &s)?;
                // SAFETY: immutable temp files live through this test.
                let wt =
                    unsafe { MappedTable::single(&wp, 0, rows, RowFormat::of(w_dtype.clone(), w_bytes)?)? };
                let st =
                    unsafe { MappedTable::single(&sp, 0, rows, RowFormat::of(s_dtype.clone(), s_bytes)?)? };
                let table = match encoding {
                    EngramEncoding::Fp8 => EngramTable::new(wt, st)?,
                    EngramEncoding::Nvfp4 => EngramTable::new_nvfp4(wt, st, 0.25)?,
                };
                sources.push(EngramLayerSource::from_engram_table(&table));
                tables.push(table);
            }
        }
        Ok((tables, sources))
    }

    #[test]
    fn production_engram_fill_switches_between_sparknest_push_and_rdma_write_and_fails_closed_on_pass2() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let dir = tempfile::tempdir()?;
        let slot_bytes = 4096usize;
        let slots = 4usize;

        // 1. Pushable OG paired FP8 & NVFP4 (two passes: Weights -> Scales) AND pre-interleaved
        //    FP8 (one contiguous pass + empty-selection rank 2 with 0 assigned bytes).
        for (case, encoding, interleaved, layer_cols, num_ranks) in [
            (
                "paired_fp8",
                EngramEncoding::Fp8,
                false,
                vec![&[5u64, 7, 3, 6][..], &[4, 8, 2, 5][..]],
                3usize,
            ),
            (
                "paired_nvfp4",
                EngramEncoding::Nvfp4,
                false,
                vec![&[4u64, 6, 5][..], &[3, 7, 4][..]],
                3usize,
            ),
            (
                "interleaved_with_empty_rank",
                EngramEncoding::Fp8,
                true,
                vec![&[6u64, 5][..]],
                3usize,
            ),
        ] {
            let sub = dir.path().join(case);
            std::fs::create_dir_all(&sub)?;
            let (tables, sources) =
                build_synthetic_tables(&sub, &layer_cols, encoding, interleaved)?;
            let map = EngramColumnMap::from_layer_columns(
                &layer_cols,
                encoding.row_bytes(),
                num_ranks,
            )?;
            let plan = EngramFillCoordinatorPlan::with_route_probe(
                &sub,
                map.clone(),
                &sources,
                Ok((sub.clone(), "coord".into())),
                |_| true,
            )?;
            assert!(plan.uses_sparknest_push(), "{case} must select SparkNest push");
            let expected_passes = if interleaved { 1 } else { 2 };
            assert_eq!(plan.push_plan()?.passes.len(), expected_passes);

            let socket = format!(
                "@cuteafd-engram-test-{}-{case}",
                std::process::id()
            );
            let hub = spawn_fake_hub(socket.clone(), sub.clone(), expected_passes, None)?;

            let mut coord_streams = Vec::with_capacity(num_ranks);
            let mut worker_streams = Vec::with_capacity(num_ranks);
            for _ in 0..num_ranks {
                let (c, w) = control_pair()?;
                coord_streams.push(c);
                worker_streams.push(w);
            }

            let published: Vec<PublishedRemoteEngramArena> = std::thread::scope(|scope| -> Result<_> {
                let workers: Vec<_> = worker_streams
                    .into_iter()
                    .enumerate()
                    .map(|(rank, mut stream)| {
                        let lib = &library;
                        let sub = &sub;
                        let map = &map;
                        let sources = &sources;
                        let socket = socket.clone();
                        scope.spawn(move || -> Result<PublishedRemoteEngramArena> {
                            let client = PushClient::at(socket, Duration::from_secs(5))?;
                            let backing = HostArenaBacking::from_owned(vec![
                                0xA5u8;
                                map.per_rank_arena_bytes()
                            ]);
                            receive_remote_engram_host_arena_passes(
                                lib,
                                sub,
                                Ok((sub.clone(), format!("spark{rank}"))),
                                |_| true,
                                map,
                                sources,
                                rank,
                                backing,
                                &client,
                                &mut stream,
                                slots,
                                slot_bytes,
                            )
                        })
                    })
                    .collect();

                let coord_client = PushClient::at(socket.clone(), Duration::from_secs(5))?;
                let table_refs: Vec<&EngramTable> = tables.iter().collect();
                let exec = execute_engram_fill::<InMemWriteBackend>(
                    &plan,
                    &coord_client,
                    |_kind, prepare| coordinate_outcome(&mut coord_streams, prepare),
                    &table_refs,
                    &mut [],
                    None,
                    Duration::from_secs(5),
                )?;
                let EngramFillExecutionReport::SparkNestPush(report) = exec else {
                    bail!("{case}: expected SparkNestPush execution report");
                };
                assert_eq!(report.passes_committed.len(), expected_passes);
                assert_eq!(report.total_bytes, map.total_payload_bytes());

                let mut out = Vec::with_capacity(num_ranks);
                for w in workers {
                    out.push(w.join().expect("worker panicked")?);
                }
                Ok(out)
            })?;
            hub.join().expect("hub panicked")?;

            // Verify byte-for-byte parity against M2c's `pack_row_range` across every row!
            for (layer, table) in tables.iter().enumerate() {
                let rows = map.layer_rows(layer).unwrap();
                let mut expected_rows = vec![0u8; rows as usize * encoding.row_bytes()];
                table.pack_row_range(0, rows as usize, &mut expected_rows, false)?;
                for row in 0..rows {
                    let loc = map.locate(layer, row)?;
                    let off = loc.remote_offset as usize;
                    assert_eq!(
                        &published[loc.rank].as_slice()[off..off + encoding.row_bytes()],
                        &expected_rows[row as usize * encoding.row_bytes()
                            ..(row as usize + 1) * encoding.row_bytes()],
                        "{case} layer {layer} row {row} mismatch"
                    );
                }
            }
            if case == "interleaved_with_empty_rank" {
                assert_eq!(published[2].delivered_bytes(), 0);
                assert_eq!(published[2].passes_committed(), 1);
            }
        }

        // 2. Fail-closed paired pass 2 abort: Pass 1 (Weights) commits, Pass 2 (Scales) aborts
        //    -> coordinator fails closed AND workers return Err without publishing partial arenas!
        {
            let sub = dir.path().join("pass2_abort");
            std::fs::create_dir_all(&sub)?;
            let cols: [&[u64]; 2] = [&[4, 5], &[3, 6]];
            let (tables, sources) =
                build_synthetic_tables(&sub, &cols, EngramEncoding::Fp8, false)?;
            let map = EngramColumnMap::from_layer_columns(&cols, ENGRAM_FP8_ROW_BYTES, 2)?;
            let plan = EngramFillCoordinatorPlan::with_route_probe(
                &sub,
                map.clone(),
                &sources,
                Ok((sub.clone(), "coord".into())),
                |_| true,
            )?;
            let socket = format!(
                "@cuteafd-engram-test-{}-pass2-abort",
                std::process::id()
            );
            let hub = spawn_fake_hub(socket.clone(), sub.clone(), 2, Some(1))?;
            let mut coord_streams = Vec::new();
            let mut worker_streams = Vec::new();
            for _ in 0..2 {
                let (c, w) = control_pair()?;
                coord_streams.push(c);
                worker_streams.push(w);
            }

            std::thread::scope(|scope| -> Result<()> {
                let workers: Vec<_> = worker_streams
                    .into_iter()
                    .enumerate()
                    .map(|(rank, mut stream)| {
                        let lib = &library;
                        let sub = &sub;
                        let map = &map;
                        let sources = &sources;
                        let socket = socket.clone();
                        scope.spawn(move || -> Result<PublishedRemoteEngramArena> {
                            let client = PushClient::at(socket, Duration::from_secs(5))?;
                            let backing = HostArenaBacking::from_owned(vec![
                                0u8;
                                map.per_rank_arena_bytes()
                            ]);
                            receive_remote_engram_host_arena_passes(
                                lib,
                                sub,
                                Ok((sub.clone(), format!("spark{rank}"))),
                                |_| true,
                                map,
                                sources,
                                rank,
                                backing,
                                &client,
                                &mut stream,
                                slots,
                                slot_bytes,
                            )
                        })
                    })
                    .collect();

                let coord_client = PushClient::at(socket.clone(), Duration::from_secs(5))?;
                let table_refs: Vec<&EngramTable> = tables.iter().collect();
                let err = execute_engram_fill::<InMemWriteBackend>(
                    &plan,
                    &coord_client,
                    |_kind, prepare| coordinate_outcome(&mut coord_streams, prepare),
                    &table_refs,
                    &mut [],
                    None,
                    Duration::from_secs(5),
                )
                .unwrap_err();
                assert!(
                    format!("{err:#}").contains("Scales")
                        && format!("{err:#}").contains("refusing partial publication"),
                    "{err:#}"
                );
                for w in workers {
                    assert!(
                        w.join().expect("worker panicked").is_err(),
                        "worker must fail closed without publishing when Scales pass aborts"
                    );
                }
                Ok(())
            })?;
            hub.join().expect("hub panicked")?;
        }

        // 3. Non-pushable snapshot (outside SparkNest) retains M2c coordinator RDMA_WRITE fallback!
        {
            let sub = dir.path().join("rdma_fallback");
            std::fs::create_dir_all(&sub)?;
            let cols: [&[u64]; 2] = [&[5, 4], &[6, 3]];
            let (tables, sources) =
                build_synthetic_tables(&sub, &cols, EngramEncoding::Fp8, false)?;
            let map = EngramColumnMap::from_layer_columns(&cols, ENGRAM_FP8_ROW_BYTES, 2)?;
            let plan = EngramFillCoordinatorPlan::with_route_probe(
                &sub,
                map.clone(),
                &sources,
                Err(std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    "not a SparkNest namespace",
                )),
                |_| false,
            )?;
            assert!(!plan.uses_sparknest_push());
            let registrar = Arc::new(InMemRegistrar::new());
            let mut staging = RegisteredHostBuffer::allocate_and_register(
                REMOTE_ARENA_THP_BYTES,
                Arc::clone(&registrar),
            )?;
            let mut arenas = Vec::new();
            let mut engines = Vec::new();
            for _ in 0..2 {
                let buf = Arc::new(Mutex::new(vec![0u8; map.per_rank_arena_bytes()]));
                let backend = InMemWriteBackend {
                    registrar: Arc::clone(&registrar),
                    arena: Arc::clone(&buf),
                    cq: VecDeque::new(),
                };
                let engine = RemoteArenaEngine::new(
                    backend,
                    EngineConfig {
                        max_inflight_write_bytes: Some(REMOTE_ARENA_THP_BYTES * 4),
                        ..EngineConfig::default()
                    },
                )?;
                arenas.push(buf);
                engines.push(engine);
            }
            let mut targets: Vec<SparkRankFillTarget<'_, InMemWriteBackend>> = engines
                .iter_mut()
                .map(|engine| SparkRankFillTarget {
                    engine,
                    fill_rkey: 0xBEEF,
                })
                .collect();
            let table_refs: Vec<&EngramTable> = tables.iter().collect();
            let unused_client = PushClient::default();
            let exec = execute_engram_fill(
                &plan,
                &unused_client,
                |_, _| panic!("non-pushable route must not invoke SparkNest push"),
                &table_refs,
                &mut targets,
                Some(&mut staging),
                Duration::from_secs(5),
            )?;
            let EngramFillExecutionReport::CoordinatorRdmaWrite { reason, report } = exec else {
                bail!("expected CoordinatorRdmaWrite fallback");
            };
            assert!(reason.contains("not inside a SparkNest namespace"), "{reason}");
            assert_eq!(report.total_bytes, map.total_payload_bytes());
            for (layer, table) in tables.iter().enumerate() {
                let rows = map.layer_rows(layer).unwrap();
                let mut expected_rows = vec![0u8; rows as usize * ENGRAM_FP8_ROW_BYTES];
                table.pack_row_range(0, rows as usize, &mut expected_rows, false)?;
                for row in 0..rows {
                    let loc = map.locate(layer, row)?;
                    let off = loc.remote_offset as usize;
                    let guard = arenas[loc.rank].lock().unwrap();
                    assert_eq!(
                        &guard[off..off + ENGRAM_FP8_ROW_BYTES],
                        &expected_rows[row as usize * ENGRAM_FP8_ROW_BYTES
                            ..(row as usize + 1) * ENGRAM_FP8_ROW_BYTES]
                    );
                }
            }
        }
        Ok(())
    }
}
