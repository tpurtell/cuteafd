//! Coordinator-side Remote Engram load route selection and single-pass contiguous SparkNest
//! host-arena push driver (Decision #163, Item #570).
//!
//! - Pushable SparkNest checkpoints (`select_engram_load_route == SparkNestPush`): builds the
//!   single-pass contiguous host-arena push plan (`build_engram_host_push_plan`) and drives it
//!   across Spark ranks (`Interleaved` directly for pre-interleaved checkpoints; `PairedBlocks`
//!   contiguous `[W_block | S_block]` blocks followed by multi-core in-place interleave on each
//!   Spark for non-strided FP8/NVFP4 checkpoints). Fails closed on any abort so partial arenas are
//!   never published.
//! - Non-pushable checkpoints (local disk / NFS / non-SparkNest): selects `SparkLocalMount`, where
//!   each Spark opens its required Engram shards directly at its snapshot path and reads/interleaves
//!   its own columns in parallel with zero coordinator data-plane involvement.

use anyhow::{Context, Result, ensure};
use cuteafd_core::push_outcome::Outcome;
use cuteafd_core::remote_arena::EngramColumnMap;
use cuteafd_loader_placement::{push_load::builder::EngramHostPushPlan, push_load::builder::EngramLayerSource, push_load::builder::EngramLoadRoute, push_load::builder::EngramPushPassKind, push_load::builder::build_engram_host_push_plan, push_load::builder::select_engram_load_route};
#[cfg(any(test, feature = "test-support"))]
use cuteafd_loader_placement::push_load::builder::select_engram_load_route_with;
use cuteafd_loader_placement::{push_load::PushClient, push_load::PushGroup, push_load::proto::RankSpec};
use cuteafd_loader_placement::OfficialV41Catalog;
use cuteafd_transport::worker_selection::push::Offer;
use std::path::Path;
#[cfg(any(test, feature = "test-support"))]
use std::path::PathBuf;

/// Coordinator plan for loading Spark-resident Remote Engram arenas across `world` ranks.
#[derive(Debug)]
pub struct EngramLoadCoordinatorPlan {
    pub route: EngramLoadRoute,
    pub column_map: EngramColumnMap,
    pub push_plan: Option<EngramHostPushPlan>,
}

impl EngramLoadCoordinatorPlan {
    /// Plans Remote Engram loading for a V4.1 checkpoint across `world` Spark ranks using live
    /// SparkNest namespace and shard xattr discovery.
    pub fn for_v41(
        snapshot: &Path,
        catalog: &OfficialV41Catalog,
        world: usize,
    ) -> Result<Self> {
        let layers = EngramLayerSource::from_v41_catalog(catalog)
            .context("extract V4.1 Engram layer sources for Spark load")?;
        ensure!(!layers.is_empty(), "V4.1 checkpoint has zero Engram layers");
        let column_map = EngramColumnMap::for_v41(layers[0].row_bytes(), world)?;
        Self::for_layers(snapshot, column_map, &layers)
    }

    /// Plans Remote Engram / PLE loading for arbitrary validated `(column_map, layers)` across
    /// `column_map.num_ranks()` Spark ranks using live SparkNest namespace and shard xattr
    /// discovery (Item #954).
    pub fn for_layers(
        snapshot: &Path,
        column_map: EngramColumnMap,
        layers: &[EngramLayerSource],
    ) -> Result<Self> {
        let route = select_engram_load_route(snapshot, layers)
            .context("select Remote Engram load route")?;
        Self::from_route(route, column_map, layers)
    }

    /// Injectable variant for deterministic CPU tests with synthetic namespaces and column maps.
    #[cfg(any(test, feature = "test-support"))]
    pub fn with_route_probe(
        snapshot: &Path,
        column_map: EngramColumnMap,
        layers: &[EngramLayerSource],
        namespace: std::io::Result<(PathBuf, String)>,
        is_push_shard: impl FnMut(&Path) -> bool,
    ) -> Result<Self> {
        let route = select_engram_load_route_with(snapshot, layers, namespace, is_push_shard)
            .context("select Remote Engram load route")?;
        Self::from_route(route, column_map, layers)
    }

    fn from_route(
        route: EngramLoadRoute,
        column_map: EngramColumnMap,
        layers: &[EngramLayerSource],
    ) -> Result<Self> {
        let push_plan = match &route {
            EngramLoadRoute::SparkNestPush { mount, .. } => Some(
                build_engram_host_push_plan(mount, &column_map, layers)
                    .context("build SparkNest Remote Engram host-arena push plan")?,
            ),
            EngramLoadRoute::SparkLocalMount { reason } => {
                tracing::info!(
                    %reason,
                    ranks = column_map.num_ranks(),
                    row_bytes = column_map.row_bytes(),
                    "Remote Engram selected Spark-local parallel mount read route"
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

    pub fn uses_sparknest_push(&self) -> bool {
        self.push_plan.is_some()
    }

    pub fn push_plan(&self) -> Result<&EngramHostPushPlan> {
        self.push_plan
            .as_ref()
            .context("Remote Engram load plan selected Spark-local mount read, not SparkNest push")
    }
}

/// Summary of a completed single-pass SparkNest host-arena push across all Spark ranks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngramHostPushReport {
    pub row_bytes: usize,
    pub interleaved: bool,
    pub pass_kind: EngramPushPassKind,
    pub total_bytes: u64,
    pub per_rank_bytes: Vec<u64>,
    pub elapsed_ms: u64,
}

/// Validates per-rank host-arena offers for the single Engram push pass and opens the hub [`PushGroup`].
pub fn prepare_pass(
    client: &PushClient,
    plan: &EngramHostPushPlan,
    world: usize,
    offers: &[Offer],
) -> Result<PushGroup> {
    let expected_arena_bytes = plan.per_rank_arena_bytes;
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
        .create(specs, &plan.plan.plan)
        .with_context(|| format!("create SparkNest push group for Remote Engram {:?} pass", plan.kind))
}

/// Settled outcome of driving the single SparkNest host-arena push pass across all Spark ranks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EngramHostPushOutcome {
    /// Pass committed across all ranks.
    Committed(EngramHostPushReport),
    /// Pass declined or aborted cleanly across the whole push group (workers dropped/unmapped
    /// their host arenas and stay alive to acknowledge `ModelAdmissionResponse::Declined`).
    Declined {
        kind: EngramPushPassKind,
        group: Option<u64>,
        reason: String,
    },
}

/// Drives the single contiguous SparkNest host-arena push pass in `plan` (`Interleaved` or
/// `PairedBlocks`) across all `world` Spark ranks, settling cleanly on `Outcome::Fallback` without
/// aborting the admission stream so every worker can send `ModelAdmissionResponse::Declined`.
pub fn drive_spark_host_push_outcome(
    client: &PushClient,
    plan: &EngramHostPushPlan,
    world: usize,
    mut run_pass: impl FnMut(
        EngramPushPassKind,
        &mut dyn FnMut(&[Offer]) -> Result<PushGroup>,
    ) -> Result<Outcome>,
) -> Result<EngramHostPushOutcome> {
    let started = std::time::Instant::now();
    let outcome = run_pass(plan.kind, &mut |offers| prepare_pass(client, plan, world, offers))
        .with_context(|| {
            format!(
                "Remote Engram host-push ({:?}) transport error",
                plan.kind
            )
        })?;
    let elapsed = started.elapsed();
    let total_bytes = plan.total_bytes();
    let aggregate_gbps = if elapsed.as_secs_f64() > 0.0 {
        total_bytes as f64 / elapsed.as_secs_f64() / 1e9
    } else {
        0.0
    };
    match outcome {
        Outcome::Committed { group, ranks } => {
            ensure!(
                ranks == world,
                "Remote Engram host-push {:?} pass committed {ranks} ranks, expected {world}",
                plan.kind
            );
            let per_rank_bytes = (0..world).map(|r| plan.rank_total_bytes(r)).collect();
            tracing::info!(
                group,
                kind = ?plan.kind,
                ranks,
                total_bytes,
                elapsed_ms = elapsed.as_millis() as u64,
                aggregate_gbps = format_args!("{aggregate_gbps:.2}"),
                "Remote Engram SparkNest host-arena push committed"
            );
            Ok(EngramHostPushOutcome::Committed(EngramHostPushReport {
                row_bytes: plan.row_bytes,
                interleaved: plan.interleaved,
                pass_kind: plan.kind,
                total_bytes,
                per_rank_bytes,
                elapsed_ms: elapsed.as_millis() as u64,
            }))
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
            let reason = format!(
                "Remote Engram SparkNest host-push ({:?}, group={group:?}) declined/aborted; refusing partial publication: {summary}",
                plan.kind
            );
            tracing::warn!(
                group,
                kind = ?plan.kind,
                %summary,
                "Remote Engram SparkNest host-arena push group settled as declined"
            );
            Ok(EngramHostPushOutcome::Declined {
                kind: plan.kind,
                group,
                reason,
            })
        }
    }
}

/// Drives the single SparkNest host-arena push pass in `plan`, failing closed immediately if it
/// declines or aborts so partial arenas are never published.
#[cfg(any(test, feature = "test-support"))]
pub fn drive_spark_host_push(
    client: &PushClient,
    plan: &EngramHostPushPlan,
    world: usize,
    run_pass: impl FnMut(
        EngramPushPassKind,
        &mut dyn FnMut(&[Offer]) -> Result<PushGroup>,
    ) -> Result<Outcome>,
) -> Result<EngramHostPushReport> {
    match drive_spark_host_push_outcome(client, plan, world, run_pass)? {
        EngramHostPushOutcome::Committed(report) => Ok(report),
        EngramHostPushOutcome::Declined { reason, .. } => anyhow::bail!("{reason}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_placement::EngramEncoding;
    use crate::shared::experts::service::push::{
        PublishedRemoteEngramArena, RemoteEngramPushOutcome, load_remote_engram_local_mount_with,
        receive_remote_engram_host_arena_passes,
    };
    use crate::shared::memory::push_host_arena::HostArenaBacking;
    use anyhow::bail;
    use cuteafd_core::DType;
    use cuteafd_core::remote_arena::ENGRAM_FP8_ROW_BYTES;
    use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
    use cuteafd_loader_placement::{push_load::Listener, push_load::proto::Event, push_load::proto::Request, push_load::slot};
    use cuteafd_loader_io::{MappedTable, RowFormat};
    use cuteafd_loader_placement::EngramTable;
    use cuteafd_transport::worker_selection::push::coordinate_outcome;
    use std::collections::HashMap;
    use std::fs::File;
    use std::net::{TcpListener, TcpStream};
    use std::os::unix::fs::FileExt;
    use std::time::Duration;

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
                    conn: cuteafd_loader_placement::push_load::Conn,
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
        let (w_dtype, w_width, s_dtype, s_width) = match encoding {
            EngramEncoding::Fp8 => (DType::F8E4M3, 256, DType::F8E8M0, 8),
            EngramEncoding::Nvfp4 => (DType::U8, 128, DType::F8E4M3, 16),
            EngramEncoding::Int8Row => (DType::U8, 256, DType::F16, 1),
            EngramEncoding::PackedRowFq6 => (DType::U8, 192, DType::F16, 1),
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
                    unsafe { MappedTable::single(&wp, 0, rows, RowFormat::of(w_dtype.clone(), w_width)?)? };
                let st =
                    unsafe { MappedTable::single(&sp, 0, rows, RowFormat::of(s_dtype.clone(), s_width)?)? };
                let table = match encoding {
                    EngramEncoding::Fp8 => EngramTable::new(wt, st)?,
                    EngramEncoding::Nvfp4 => EngramTable::new_nvfp4(wt, st, 0.25)?,
                    EngramEncoding::Int8Row => EngramTable::new_int8row(wt, st)?,
                    EngramEncoding::PackedRowFq6 => EngramTable::new_packedrow_fq6(
                        wt,
                        st,
                        cuteafd_loader_io::formats::fitq2::FITQ2_FQ6_UNIT_BITS,
                    )?,
                };
                sources.push(EngramLayerSource::from_engram_table(&table));
                tables.push(table);
            }
        }
        Ok((tables, sources))
    }

    #[test]
    fn production_engram_load_handles_sparknest_bulk_push_local_mount_and_fail_closed() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let dir = tempfile::tempdir()?;
        let slot_bytes = 4096usize;
        let slots = 4usize;

        // 1. Pushable OG paired FP8 & NVFP4 (SINGLE contiguous PairedBlocks pass + parallel
        //    in-place interleave!) AND pre-interleaved FP8 (single contiguous pass + empty rank 2).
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
            let plan = EngramLoadCoordinatorPlan::with_route_probe(
                &sub,
                map.clone(),
                &sources,
                Ok((sub.clone(), "coord".into())),
                |_| true,
            )?;
            assert!(plan.uses_sparknest_push(), "{case} must select SparkNest push");
            assert!(
                plan.push_plan()?.plan.plan.patterns.iter().all(|p| p.dims.is_empty()),
                "{case} must emit 100% contiguous bulk patterns (zero per-row scatter)"
            );

            let socket = format!(
                "@cuteafd-engram-test-{}-{case}",
                std::process::id()
            );
            let hub = spawn_fake_hub(socket.clone(), sub.clone(), 1, None)?;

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
                            match receive_remote_engram_host_arena_passes(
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
                            )? {
                                RemoteEngramPushOutcome::Accepted { arena, .. } => Ok(arena),
                                RemoteEngramPushOutcome::Declined { reason } => {
                                    bail!("unexpected decline on happy path: {reason}")
                                }
                            }
                        })
                    })
                    .collect();

                let coord_client = PushClient::at(socket.clone(), Duration::from_secs(5))?;
                let report = drive_spark_host_push(
                    &coord_client,
                    plan.push_plan()?,
                    map.num_ranks(),
                    |_kind, prepare| coordinate_outcome(&mut coord_streams, prepare),
                )?;
                assert_eq!(report.total_bytes, map.total_payload_bytes());
                assert_eq!(report.interleaved, interleaved);

                let mut out = Vec::with_capacity(num_ranks);
                for w in workers {
                    out.push(w.join().expect("worker panicked")?);
                }
                Ok(out)
            })?;
            hub.join().expect("hub panicked")?;

            // Verify byte-for-byte parity against `EngramTable::pack_row_range` across every row!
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

        // 2. Fail-closed single-pass abort: rank 0 receives truncated delivery -> push group
        //    settles as Declined on coordinator AND EVERY worker drops its arena cleanly!
        {
            let sub = dir.path().join("pass_abort");
            std::fs::create_dir_all(&sub)?;
            let cols: [&[u64]; 2] = [&[4, 5], &[3, 6]];
            let (_tables, sources) =
                build_synthetic_tables(&sub, &cols, EngramEncoding::Fp8, false)?;
            let map = EngramColumnMap::from_layer_columns(&cols, ENGRAM_FP8_ROW_BYTES, 2)?;
            let plan = EngramLoadCoordinatorPlan::with_route_probe(
                &sub,
                map.clone(),
                &sources,
                Ok((sub.clone(), "coord".into())),
                |_| true,
            )?;
            let socket = format!(
                "@cuteafd-engram-test-{}-pass-abort",
                std::process::id()
            );
            let hub = spawn_fake_hub(socket.clone(), sub.clone(), 1, Some(0))?;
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
                        scope.spawn(move || -> Result<RemoteEngramPushOutcome<PublishedRemoteEngramArena>> {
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
                let err = drive_spark_host_push(
                    &coord_client,
                    plan.push_plan()?,
                    2,
                    |_kind, prepare| coordinate_outcome(&mut coord_streams, prepare),
                )
                .unwrap_err();
                assert!(
                    format!("{err:#}").contains("PairedBlocks")
                        && format!("{err:#}").contains("refusing partial publication"),
                    "{err:#}"
                );
                for w in workers {
                    let outcome = w.join().expect("worker panicked")?;
                    assert!(
                        matches!(outcome, RemoteEngramPushOutcome::Declined { .. }),
                        "worker must settle cleanly as Declined (arena unmapped) when pass aborts"
                    );
                }
                Ok(())
            })?;
            hub.join().expect("hub panicked")?;
        }

        // 3. Non-SparkNest snapshot selects SparkLocalMount: each Spark reads & interleaves its
        //    assigned columns directly in parallel (zero coordinator RDMA write, zero push), AND
        //    missing shards fail closed naming the exact missing shard!
        {
            for (case, encoding, interleaved) in [
                ("local_mount_fp8", EngramEncoding::Fp8, false),
                ("local_mount_nvfp4", EngramEncoding::Nvfp4, false),
                ("local_mount_strided", EngramEncoding::Fp8, true),
            ] {
                let sub = dir.path().join(case);
                std::fs::create_dir_all(&sub)?;
                let cols: [&[u64]; 2] = [&[5, 4, 7], &[6, 3, 5]];
                let (tables, sources) =
                    build_synthetic_tables(&sub, &cols, encoding, interleaved)?;
                let map = EngramColumnMap::from_layer_columns(&cols, encoding.row_bytes(), 2)?;
                let plan = EngramLoadCoordinatorPlan::with_route_probe(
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
                assert!(matches!(plan.route, EngramLoadRoute::SparkLocalMount { .. }));

                let mut rank_arenas = Vec::with_capacity(2);
                for rank in 0..2 {
                    let outcome = load_remote_engram_local_mount_with(
                        &map,
                        &sources,
                        rank,
                        |bytes| Ok(HostArenaBacking::from_owned(vec![0xCCu8; bytes])),
                        HostArenaBacking::into_vec,
                        4,
                    )?;
                    let RemoteEngramPushOutcome::Accepted {
                        arena,
                        delivered_bytes,
                        ..
                    } = outcome
                    else {
                        bail!("{case} rank {rank} local-mount unexpectedly declined");
                    };
                    assert_eq!(delivered_bytes, map.rank_used_bytes(rank).unwrap());
                    rank_arenas.push(arena);
                }
                for (layer, table) in tables.iter().enumerate() {
                    let rows = map.layer_rows(layer).unwrap();
                    let mut expected_rows = vec![0u8; rows as usize * encoding.row_bytes()];
                    table.pack_row_range(0, rows as usize, &mut expected_rows, false)?;
                    for row in 0..rows {
                        let loc = map.locate(layer, row)?;
                        let off = loc.remote_offset as usize;
                        assert_eq!(
                            &rank_arenas[loc.rank][off..off + encoding.row_bytes()],
                            &expected_rows[row as usize * encoding.row_bytes()
                                ..(row as usize + 1) * encoding.row_bytes()],
                            "{case} layer {layer} row {row} mismatch"
                        );
                    }
                }
            }

            // Missing shard on SparkLocalMount fails closed naming the missing shard BEFORE alloc.
            let sub_missing = dir.path().join("local_mount_missing");
            std::fs::create_dir_all(&sub_missing)?;
            let cols: [&[u64]; 1] = [&[4, 4]];
            let (_tables, sources) =
                build_synthetic_tables(&sub_missing, &cols, EngramEncoding::Fp8, false)?;
            let map = EngramColumnMap::from_layer_columns(&cols, ENGRAM_FP8_ROW_BYTES, 2)?;
            let missing_file = sub_missing.join("Fp8_l0_s.bin");
            std::fs::remove_file(&missing_file)?;
            let mut allocated = false;
            let err = load_remote_engram_local_mount_with(
                &map,
                &sources,
                0,
                |bytes| {
                    allocated = true;
                    Ok(HostArenaBacking::from_owned(vec![0u8; bytes]))
                },
                HostArenaBacking::into_vec,
                2,
            )
            .err()
            .expect("missing Engram shard on SparkLocalMount must fail closed");
            assert!(!allocated, "missing shard must fail closed before THP allocation");
            assert!(
                format!("{err:#}").contains("Fp8_l0_s.bin"),
                "missing-shard error must name missing shard: {err:#}"
            );
        }
        Ok(())
    }

    /// RFC #570 PR 1b named test #1 (`#1712 B1`):
    /// 1. Pre-offer THP allocation failure on 1 of 4 ranks declines the SparkNest push group
    ///    cleanly so EVERY accepting sibling immediately drops/unmaps its 2 MiB `ThpHostArena`
    ///    (`unregistered_thp_bytes()` returns to baseline; `0` bytes retained, zero worker kill).
    /// 2. 2-pass non-strided `Weights` + `Scales` pass-2 abort unmaps EVERY rank's already-filled
    ///    pass-1 `ThpHostArena` (`unregistered_thp_bytes()` returns to baseline, all ranks settle
    ///    cleanly as `Declined`).
    #[test]
    fn sparknest_push_single_rank_decline_unmaps_all_sibling_arenas() -> Result<()> {
        use crate::shared::experts::service::push::{
            allocate_remote_engram_host_arena_with_system,
            receive_remote_engram_host_arena_passes_with,
        };
        use cuteafd_ffi::thp_arena::{unregistered_thp_bytes, ThpHostArena};
        use cuteafd_transport::remote_arena::control::test_fabric::{
            RefusingThpSystem, SyntheticThpSystem,
        };

        let _lock = crate::shared::memory_report::reconcile::test_remote_arena_lock();
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let dir = tempfile::tempdir()?;
        let slots = 8usize;
        let slot_bytes = 64 * 1024usize;
        let thp_before = unregistered_thp_bytes();

        // --- Part 1: 4-rank pre-offer THP allocation refusal on rank 1 ---
        {
            let sub = dir.path().join("single_rank_oom_decline");
            std::fs::create_dir_all(&sub)?;
            let cols: [&[u64]; 2] = [&[4, 4, 4, 4], &[4, 4, 4, 4]];
            let (_tables, sources) =
                build_synthetic_tables(&sub, &cols, EngramEncoding::Fp8, true)?;
            let map = EngramColumnMap::from_layer_columns(&cols, ENGRAM_FP8_ROW_BYTES, 4)?;
            let plan = EngramLoadCoordinatorPlan::with_route_probe(
                &sub,
                map.clone(),
                &sources,
                Ok((sub.clone(), "coord".into())),
                |_| true,
            )?;
            let mut coord_streams = Vec::with_capacity(4);
            let mut worker_streams = Vec::with_capacity(4);
            for _ in 0..4 {
                let (c, w) = control_pair()?;
                coord_streams.push(c);
                worker_streams.push(w);
            }

            let worker_outcomes: Vec<RemoteEngramPushOutcome<ThpHostArena>> =
                std::thread::scope(|scope| -> Result<_> {
                    let workers: Vec<_> = worker_streams
                        .into_iter()
                        .enumerate()
                        .map(|(rank, mut stream)| {
                            let lib = &library;
                            let sub = &sub;
                            let map = &map;
                            let sources = &sources;
                            scope.spawn(move || -> Result<RemoteEngramPushOutcome<ThpHostArena>> {
                                let client = PushClient::default();
                                receive_remote_engram_host_arena_passes_with(
                                    lib,
                                    sub,
                                    Ok((sub.clone(), format!("spark{rank}"))),
                                    |_| true,
                                    map,
                                    sources,
                                    rank,
                                    move |bytes| {
                                        if rank == 1 {
                                            allocate_remote_engram_host_arena_with_system(
                                                bytes,
                                                &RefusingThpSystem,
                                            )
                                        } else {
                                            allocate_remote_engram_host_arena_with_system(
                                                bytes,
                                                &SyntheticThpSystem,
                                            )
                                        }
                                    },
                                    HostArenaBacking::into_thp,
                                    &client,
                                    &mut stream,
                                    slots,
                                    slot_bytes,
                                )
                            })
                        })
                        .collect();

                    let coord_result = plan.push_plan().and_then(|push_plan| {
                        drive_spark_host_push_outcome(
                            &PushClient::default(),
                            push_plan,
                            4,
                            |_kind, prepare| coordinate_outcome(&mut coord_streams, prepare),
                        )
                    });
                    drop(coord_streams);
                    let worker_results: Vec<_> = workers
                        .into_iter()
                        .map(|w| w.join().expect("worker panicked"))
                        .collect();
                    match coord_result? {
                        EngramHostPushOutcome::Declined { reason, .. } => {
                            assert!(
                                reason.contains("rank 1") && reason.contains("allocate 2 MiB THP"),
                                "expected rank 1 THP refusal in group decline reason: {reason}"
                            );
                        }
                        EngramHostPushOutcome::Committed(_) => {
                            bail!("expected group decline when rank 1 THP allocation fails");
                        }
                    }
                    worker_results.into_iter().collect::<Result<Vec<_>>>()
                })?;

            for (rank, outcome) in worker_outcomes.into_iter().enumerate() {
                match outcome {
                    RemoteEngramPushOutcome::Declined { reason } => {
                        assert!(
                            reason.contains("rank 1"),
                            "rank {rank} decline reason should cite rank 1 cause: {reason}"
                        );
                    }
                    RemoteEngramPushOutcome::Accepted { .. } => {
                        bail!("rank {rank} must not accept arena when sibling rank 1 declined");
                    }
                }
            }
            assert_eq!(
                unregistered_thp_bytes(),
                thp_before,
                "ALL accepting sibling ranks (0, 2, 3) must unmap their ThpHostArenas immediately on decline"
            );
        }

        // --- Part 2: single-pass PairedBlocks abort unmaps real ThpHostArenas on ALL ranks ---
        {
            let sub = dir.path().join("pass_abort_thp_unmap");
            std::fs::create_dir_all(&sub)?;
            let cols: [&[u64]; 2] = [&[4, 5], &[3, 6]];
            let (_tables, sources) =
                build_synthetic_tables(&sub, &cols, EngramEncoding::Fp8, false)?;
            let map = EngramColumnMap::from_layer_columns(&cols, ENGRAM_FP8_ROW_BYTES, 2)?;
            let plan = EngramLoadCoordinatorPlan::with_route_probe(
                &sub,
                map.clone(),
                &sources,
                Ok((sub.clone(), "coord".into())),
                |_| true,
            )?;
            let socket = format!(
                "@cuteafd-engram-test-{}-pass-thp-unmap",
                std::process::id()
            );
            let hub = spawn_fake_hub(socket.clone(), sub.clone(), 1, Some(0))?;
            let mut coord_streams = Vec::new();
            let mut worker_streams = Vec::new();
            for _ in 0..2 {
                let (c, w) = control_pair()?;
                coord_streams.push(c);
                worker_streams.push(w);
            }

            let worker_outcomes: Vec<RemoteEngramPushOutcome<ThpHostArena>> =
                std::thread::scope(|scope| -> Result<_> {
                    let workers: Vec<_> = worker_streams
                        .into_iter()
                        .enumerate()
                        .map(|(rank, mut stream)| {
                            let lib = &library;
                            let sub = &sub;
                            let map = &map;
                            let sources = &sources;
                            let socket = socket.clone();
                            scope.spawn(move || -> Result<RemoteEngramPushOutcome<ThpHostArena>> {
                                let client = PushClient::at(socket, Duration::from_secs(5))?;
                                receive_remote_engram_host_arena_passes_with(
                                    lib,
                                    sub,
                                    Ok((sub.clone(), format!("spark{rank}"))),
                                    |_| true,
                                    map,
                                    sources,
                                    rank,
                                    |bytes| {
                                        allocate_remote_engram_host_arena_with_system(
                                            bytes,
                                            &SyntheticThpSystem,
                                        )
                                    },
                                    HostArenaBacking::into_thp,
                                    &client,
                                    &mut stream,
                                    slots,
                                    slot_bytes,
                                )
                            })
                        })
                        .collect();

                    let coord_result = (|| -> Result<_> {
                        let coord_client = PushClient::at(socket.clone(), Duration::from_secs(5))?;
                        drive_spark_host_push_outcome(
                            &coord_client,
                            plan.push_plan()?,
                            2,
                            |_kind, prepare| coordinate_outcome(&mut coord_streams, prepare),
                        )
                    })();
                    drop(coord_streams);
                    let worker_results: Vec<_> = workers
                        .into_iter()
                        .map(|w| w.join().expect("worker panicked"))
                        .collect();
                    let coord_outcome = coord_result?;
                    assert!(
                        matches!(
                            coord_outcome,
                            EngramHostPushOutcome::Declined {
                                kind: EngramPushPassKind::PairedBlocks { .. },
                                ..
                            }
                        ),
                        "expected PairedBlocks group decline, got {coord_outcome:?}"
                    );
                    worker_results.into_iter().collect::<Result<Vec<_>>>()
                })?;
            hub.join().expect("hub panicked")?;

            assert!(worker_outcomes
                .iter()
                .all(|o| matches!(o, RemoteEngramPushOutcome::Declined { .. })));
            assert_eq!(
                unregistered_thp_bytes(),
                thp_before,
                "both ranks must unmap pass-1 ThpHostArenas when pass 2 aborts"
            );
        }

        Ok(())
    }

    /// Review #1714 (1) named test #2a: failures inside the final pass (THP conversion failure
    /// AND delivered-byte verification mismatch) run BEFORE `Frame::Completed`, so the coordinator
    /// sends `Commit { success: false }` to every rank, every rank drops/unmaps its `ThpHostArena`
    /// before `Drained`, and all ranks settle cleanly as `Declined` (`0` bytes retained).
    #[test]
    fn sparknest_push_final_pass_failure_unmaps_all_ranks_before_ack() -> Result<()> {
        use crate::shared::experts::service::push::{
            allocate_remote_engram_host_arena_with_system,
            receive_host_arena_with_ring_and_finalize,
            receive_remote_engram_host_arena_passes_with, HostArenaPassOutcome,
        };
        use crate::shared::memory::weight_arena::ExpectedCoverage;
        use cuteafd_ffi::thp_arena::{unregistered_thp_bytes, ThpHostArena};
        use cuteafd_transport::remote_arena::control::test_fabric::SyntheticThpSystem;

        let _lock = crate::shared::memory_report::reconcile::test_remote_arena_lock();
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let dir = tempfile::tempdir()?;
        let slots = 8usize;
        let slot_bytes = 64 * 1024usize;
        let thp_before = unregistered_thp_bytes();

        // --- Subcase A: `into_thp_arena` fails on rank 1 inside the final pass (before Completed) ---
        {
            let sub = dir.path().join("final_pass_thp_fail");
            std::fs::create_dir_all(&sub)?;
            let cols: [&[u64]; 2] = [&[4, 4], &[4, 4]];
            let (_tables, sources) =
                build_synthetic_tables(&sub, &cols, EngramEncoding::Fp8, false)?;
            let map = EngramColumnMap::from_layer_columns(&cols, ENGRAM_FP8_ROW_BYTES, 2)?;
            let plan = EngramLoadCoordinatorPlan::with_route_probe(
                &sub,
                map.clone(),
                &sources,
                Ok((sub.clone(), "coord".into())),
                |_| true,
            )?;
            let socket = format!(
                "@cuteafd-engram-test-{}-final-pass-thp-fail",
                std::process::id()
            );
            let hub = spawn_fake_hub(socket.clone(), sub.clone(), 1, None)?;
            let mut coord_streams = Vec::new();
            let mut worker_streams = Vec::new();
            for _ in 0..2 {
                let (c, w) = control_pair()?;
                coord_streams.push(c);
                worker_streams.push(w);
            }

            let outcomes: Vec<RemoteEngramPushOutcome<ThpHostArena>> =
                std::thread::scope(|scope| -> Result<_> {
                    let workers: Vec<_> = worker_streams
                        .into_iter()
                        .enumerate()
                        .map(|(rank, mut stream)| {
                            let lib = &library;
                            let sub = &sub;
                            let map = &map;
                            let sources = &sources;
                            let socket = socket.clone();
                            scope.spawn(move || -> Result<RemoteEngramPushOutcome<ThpHostArena>> {
                                let client = PushClient::at(socket, Duration::from_secs(5))?;
                                receive_remote_engram_host_arena_passes_with(
                                    lib,
                                    sub,
                                    Ok((sub.clone(), format!("spark{rank}"))),
                                    |_| true,
                                    map,
                                    sources,
                                    rank,
                                    move |bytes| {
                                        if rank == 1 {
                                            // Non-THP backing causes `into_thp()` to fail inside
                                            // the final Scales pass BEFORE `Frame::Completed`!
                                            Ok(HostArenaBacking::from_owned(vec![0u8; bytes]))
                                        } else {
                                            allocate_remote_engram_host_arena_with_system(
                                                bytes,
                                                &SyntheticThpSystem,
                                            )
                                        }
                                    },
                                    HostArenaBacking::into_thp,
                                    &client,
                                    &mut stream,
                                    slots,
                                    slot_bytes,
                                )
                            })
                        })
                        .collect();

                    let coord_result = (|| -> Result<_> {
                        let coord_client = PushClient::at(socket.clone(), Duration::from_secs(5))?;
                        drive_spark_host_push_outcome(
                            &coord_client,
                            plan.push_plan()?,
                            2,
                            |_kind, prepare| coordinate_outcome(&mut coord_streams, prepare),
                        )
                    })();
                    drop(coord_streams);
                    let worker_results: Vec<_> = workers
                        .into_iter()
                        .map(|w| w.join().expect("worker panicked"))
                        .collect();
                    match coord_result? {
                        EngramHostPushOutcome::Declined { kind, reason, .. } => {
                            assert!(matches!(kind, EngramPushPassKind::PairedBlocks { .. }));
                            assert!(
                                reason.contains("rank 1") && reason.contains("not a ThpHostArena"),
                                "expected rank 1 final-pass into_thp error: {reason}"
                            );
                        }
                        EngramHostPushOutcome::Committed(_) => {
                            bail!("final-pass into_thp failure must abort the push group");
                        }
                    }
                    worker_results.into_iter().collect::<Result<Vec<_>>>()
                })?;
            hub.join().expect("hub panicked")?;

            assert!(outcomes
                .iter()
                .all(|o| matches!(o, RemoteEngramPushOutcome::Declined { .. })));
            assert_eq!(
                unregistered_thp_bytes(),
                thp_before,
                "rank 0 real ThpHostArena must be unmapped before Drained when rank 1 fails into_thp in final pass"
            );
        }

        // --- Subcase B: delivered byte-count mismatch on rank 1 inside the final pass ---
        {
            let sub = dir.path().join("final_pass_byte_mismatch");
            std::fs::create_dir_all(&sub)?;
            let cols: [&[u64]; 2] = [&[4, 4], &[4, 4]];
            let (_tables, sources) =
                build_synthetic_tables(&sub, &cols, EngramEncoding::Fp8, true)?;
            let map = EngramColumnMap::from_layer_columns(&cols, ENGRAM_FP8_ROW_BYTES, 2)?;
            let plan = EngramLoadCoordinatorPlan::with_route_probe(
                &sub,
                map.clone(),
                &sources,
                Ok((sub.clone(), "coord".into())),
                |_| true,
            )?;
            let socket = format!(
                "@cuteafd-engram-test-{}-final-pass-byte-mismatch",
                std::process::id()
            );
            let hub = spawn_fake_hub(socket.clone(), sub.clone(), 1, None)?;
            let mut coord_streams = Vec::new();
            let mut worker_streams = Vec::new();
            for _ in 0..2 {
                let (c, w) = control_pair()?;
                coord_streams.push(c);
                worker_streams.push(w);
            }
            let pass_plan = &plan.push_plan()?.plan;
            let arena_bytes = map.per_rank_arena_bytes();

            std::thread::scope(|scope| -> Result<()> {
                let workers: Vec<_> = worker_streams
                    .into_iter()
                    .enumerate()
                    .map(|(rank, mut stream)| {
                        let lib = &library;
                        let socket = socket.clone();
                        let expected = ExpectedCoverage::from_plan(pass_plan, rank as u32).unwrap();
                        let rank_used = map.rank_used_bytes(rank).unwrap();
                        scope.spawn(move || -> Result<HostArenaPassOutcome<ThpHostArena>> {
                            let client = PushClient::at(socket, Duration::from_secs(5))?;
                            let backing = allocate_remote_engram_host_arena_with_system(
                                arena_bytes,
                                &SyntheticThpSystem,
                            )?;
                            let offer = Offer {
                                rank,
                                host: format!("spark{rank}"),
                                arena_bytes: arena_bytes as u64,
                                placement: Vec::new(),
                            };
                            let cuteafd_transport::worker_selection::push::Begin::Join(creds) =
                                cuteafd_transport::worker_selection::push::offer_with(
                                    &mut stream,
                                    Ok(offer),
                                )?
                            else {
                                bail!("unexpected offer decline in byte-mismatch test");
                            };
                            receive_host_arena_with_ring_and_finalize(
                                lib,
                                backing,
                                expected,
                                rank,
                                &client,
                                &mut stream,
                                creds,
                                slots,
                                slot_bytes,
                                move |delivered| {
                                    // Perturb rank 1's expected delivered byte count by one FP8 row
                                    // (any nonzero delta triggers the final-pass verification mismatch).
                                    const MISMATCH_DELTA_BYTES: u64 = ENGRAM_FP8_ROW_BYTES as u64;
                                    let expected_bytes = if rank == 1 {
                                        rank_used + MISMATCH_DELTA_BYTES
                                    } else {
                                        rank_used
                                    };
                                    ensure!(
                                        delivered.delivered_bytes() == expected_bytes,
                                        "Spark rank {rank} Remote Engram delivered {} B differs from planned {expected_bytes} B",
                                        delivered.delivered_bytes()
                                    );
                                    delivered.into_backing().into_thp()
                                },
                            )
                        })
                    })
                    .collect();

                let coord_result = (|| -> Result<_> {
                    let coord_client = PushClient::at(socket.clone(), Duration::from_secs(5))?;
                    drive_spark_host_push_outcome(
                        &coord_client,
                        plan.push_plan()?,
                        2,
                        |_kind, prepare| coordinate_outcome(&mut coord_streams, prepare),
                    )
                })();
                drop(coord_streams);
                let worker_results: Vec<_> = workers
                    .into_iter()
                    .map(|w| w.join().expect("worker panicked"))
                    .collect();
                match coord_result? {
                    EngramHostPushOutcome::Declined { reason, .. } => {
                        assert!(
                            reason.contains("rank 1") && reason.contains("differs from planned"),
                            "expected rank 1 delivered-byte mismatch reason: {reason}"
                        );
                    }
                    EngramHostPushOutcome::Committed(_) => {
                        bail!("final-pass delivered-byte mismatch must abort the push group");
                    }
                }
                for outcome in worker_results {
                    let outcome = outcome?;
                    assert!(
                        matches!(outcome, HostArenaPassOutcome::Aborted { .. }),
                        "every rank must abort and drop its ThpHostArena when rank 1 fails final-pass byte verification"
                    );
                }
                Ok(())
            })?;
            hub.join().expect("hub panicked")?;
            assert_eq!(
                unregistered_thp_bytes(),
                thp_before,
                "both ranks must unmap their ThpHostArenas on final-pass byte-count mismatch"
            );
        }

        Ok(())
    }
}
