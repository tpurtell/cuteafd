//! `magi2-sparkd` / `cuteafd-magi2 spark-worker` resident Spark worker daemon.
//!
//! Assigns static whole-head NVFP4 MoE ownership (`2` heads = `1` intact 2-head part = `30.375 GiB`
//! packed CuTe `32x4x4` NVFP4 per Spark in `4+12`) + FP32 router slices + optional Shard-1
//! attention weights (`--spark-attn-heads`), validates exact `other_bytes == 0` memory ledger fit
//! against `121 GiB` GB10 Sparks BEFORE allocating, serves `M2AF`/`M2AT`/`M2AC` requests over TCP
//! (or RoCE/ibverbs), and cleanly shuts down on `SIGTERM` / `SIGINT`.

use anyhow::{bail, ensure, Context, Result};
use clap::Args;
use magi2_core::extent_plan::{DeviceRank, HeadAssignment};
use magi2_core::memory_ledger::{DEFAULT_SPARK_USABLE_BYTES, GIB, MIB};
use magi2_dit::cuda_runtime::Magi2ProgramsManifest;
use magi2_dit::engine::Magi2DitEngine;
use magi2_dit::weight_arena::{
    CheckpointHeaderBundle, ClusterArenaRequest, ClusterWeightArenaPlan, DeviceWeightArenaPlan,
};
use magi2_fabric::network_fabric::{
    execute_spark_attention_wire_request, MockComputeSparkHandler,
};
use magi2_fabric::AttentionHeadAssignment;
use magi2_serve::backend::mock_serve_40l_16head_geometry;
use magi2_transport::{
    M2afSparkHandler, M2afTransportMode, MoeWaveRequest, SparkAttentionRequest, SparkWorkerInfo,
    TcpM2afWorkerServer,
};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

static GLOBAL_SHUTDOWN: AtomicBool = AtomicBool::new(false);

extern "C" fn handle_termination_signal(_sig: libc::c_int) {
    GLOBAL_SHUTDOWN.store(true, Ordering::Release);
}

fn install_signal_handlers() {
    GLOBAL_SHUTDOWN.store(false, Ordering::Release);
    let handler_addr = (handle_termination_signal as extern "C" fn(libc::c_int)) as *const ()
        as libc::sighandler_t;
    // SAFETY: `handle_termination_signal` only sets an async-signal-safe `AtomicBool`.
    unsafe {
        libc::signal(libc::SIGTERM, handler_addr);
        libc::signal(libc::SIGINT, handler_addr);
    }
}

#[derive(Args, Debug, Clone)]
pub struct SparkWorkerArgs {
    /// Zero-based Spark worker rank (`0..world-1`, e.g. `0..5`).
    #[arg(long)]
    pub rank: u8,
    /// Total Spark worker world size (default `6`).
    #[arg(long, default_value_t = 6)]
    pub world: u8,
    /// Listen address for `M2AF` / `M2AT` / `M2AC` requests (e.g. `0.0.0.0:9100`).
    #[arg(long, default_value = "127.0.0.1:9100")]
    pub listen: String,
    /// Path to `DAGroup-PKU/RBA-MAGI-2-NVFP4` directory (required in production mode).
    #[arg(long)]
    pub checkpoint: Option<PathBuf>,
    /// Coordinator RTX count (`1` or `2`, default `2`).
    #[arg(long, default_value_t = 2)]
    pub rtx: u8,
    /// Local RTX MoE head count (`4` for `4+12`, `0` for `0+16`, default `4`).
    #[arg(long, default_value_t = 4)]
    pub heads_rtx: u8,
    /// Optional Spark-distributed attention Q head count (`0`, `16`, `32`, `48`).
    #[arg(long, default_value_t = 0)]
    pub spark_attn_heads: u8,
    /// Wire transport mode: `tcp`, `roce`, or `auto` (default `tcp`).
    #[arg(long, default_value = "tcp")]
    pub transport: String,
    /// Optional path to `MAGI2_PROGRAMS.json` AOT cubin export directory (required for GPU execution).
    #[arg(long)]
    pub programs: Option<PathBuf>,
    /// CUDA device ordinal on this Spark host (default `0`).
    #[arg(long, default_value_t = 0)]
    pub device: i32,
    /// Explicit opt-in mock-compute handler for CPU/loopback integration testing (NEVER silent!).
    #[arg(long, default_value_t = false)]
    pub mock_compute: bool,
}

/// Production Spark worker handler backed by a verified single-arena static NVFP4 weight plan.
/// Fails closed if `cuda-ops` / GPU cubin execution handle is not attached (zero silent CPU fallback).
struct ProductionSparkHandler {
    info: SparkWorkerInfo,
    arena_plan: DeviceWeightArenaPlan,
    programs_verified: bool,
    cuda_ops_linked: bool,
}

impl M2afSparkHandler for ProductionSparkHandler {
    fn worker_info(&self) -> SparkWorkerInfo {
        self.info.clone()
    }

    fn handle_moe_wave(&self, req: &MoeWaveRequest) -> Result<Vec<u16>> {
        ensure!(
            req.head_mask == self.info.head_mask,
            "spark{} head_mask mismatch: got 0x{:04x}, expected 0x{:04x}",
            self.info.rank,
            req.head_mask,
            self.info.head_mask
        );
        if !self.cuda_ops_linked {
            bail!(
                "magi2-sparkd rank {} built without --features cuda-ops; refusing silent CPU fallback",
                self.info.rank
            );
        }
        if !self.programs_verified {
            bail!(
                "magi2-sparkd rank {} missing verified --programs SM121a cubin manifest; refusing execution",
                self.info.rank
            );
        }
        bail!(
            "magi2-sparkd rank {} (arena {:.2} GiB packed NVFP4, {} heads) requires live GPU cubin device context",
            self.info.rank,
            self.arena_plan.total_arena_bytes as f64 / GIB as f64,
            self.arena_plan.owned_moe_heads.len()
        )
    }

    fn handle_attention(&self, req: &SparkAttentionRequest) -> Result<Vec<u8>> {
        ensure!(
            !self.info.owned_attn_q_heads.is_empty(),
            "spark{} has no Spark-distributed attention heads assigned",
            self.info.rank
        );
        if !self.cuda_ops_linked {
            bail!(
                "magi2-sparkd rank {} built without --features cuda-ops for attention offload",
                self.info.rank
            );
        }
        execute_spark_attention_wire_request(&req.payload, magi2_dit::attention::SinkMode::OnlineFused)
    }
}

/// Validates arguments, plans the single static Spark weight arena & memory ledger (`other_bytes == 0`),
/// binds the `M2AF` TCP listener, and serves until `SIGTERM` / `SIGINT` or `M2AC Shutdown`.
pub fn run_spark_worker(args: &SparkWorkerArgs) -> Result<()> {
    ensure!(args.world >= 1, "--world must be >= 1");
    ensure!(
        args.rank < args.world,
        "--rank {} must be < --world {}",
        args.rank,
        args.world
    );
    let mode = M2afTransportMode::parse_str(&args.transport)?;
    let resolved_mode = mode.resolve();
    if mode == M2afTransportMode::RoceIbverbs && !M2afTransportMode::probe_roce_ibverbs_available()
    {
        bail!("--transport roce requested, but no /sys/class/infiniband HCA detected on this host");
    }

    let head_assign = HeadAssignment::heterogeneous(args.rtx, args.heads_rtx, args.world)?;
    let spark_rank = DeviceRank::Spark(args.rank);
    let owned_heads = head_assign
        .rank_heads
        .get(&spark_rank)
        .cloned()
        .unwrap_or_default();
    let head_mask = head_assign.head_mask_for(spark_rank);

    let attn_assign = AttentionHeadAssignment::build(
        64,
        8,
        args.rtx,
        args.world,
        args.spark_attn_heads,
    )?;
    let owned_attn_q = attn_assign
        .rank_q_heads
        .get(&spark_rank)
        .cloned()
        .unwrap_or_default();
    let owned_attn_kv = attn_assign
        .rank_kv_heads
        .get(&spark_rank)
        .cloned()
        .unwrap_or_default();

    let handler: Arc<dyn M2afSparkHandler> = if args.mock_compute {
        let geom = mock_serve_40l_16head_geometry();
        let (_eng, ref_moe) = Magi2DitEngine::build_deterministic_test_engine(geom)?;
        let mock = MockComputeSparkHandler::new(
            args.rank,
            args.world,
            owned_heads.clone(),
            owned_attn_q.clone(),
            owned_attn_kv.clone(),
            Arc::new(ref_moe),
        );
        tracing::info!(
            rank = args.rank,
            world = args.world,
            heads = ?owned_heads,
            attn_q_heads = owned_attn_q.len(),
            listen = %args.listen,
            "starting magi2-sparkd in explicit --mock-compute mode"
        );
        Arc::new(mock)
    } else {
        let ckpt = args.checkpoint.as_ref().context(
            "production magi2-sparkd requires --checkpoint <dir> (or explicit --mock-compute for CPU smoke)",
        )?;
        let bundle = CheckpointHeaderBundle::from_checkpoint_dir(ckpt)?;
        let mut req = ClusterArenaRequest::default();
        req.rtx_count = args.rtx;
        req.spark_count = args.world;
        req.heads_rtx = args.heads_rtx;
        req.spark_attn_heads = args.spark_attn_heads;
        let cluster_plan = ClusterWeightArenaPlan::plan(&bundle, &req)?;
        let dev_plan = cluster_plan
            .devices
            .get(&spark_rank)
            .cloned()
            .context("missing Spark device arena plan")?;
        let ledger = cluster_plan
            .ledgers
            .get(&spark_rank)
            .context("missing Spark memory ledger")?;
        let used = ledger.total_bytes()?;
        ensure!(
            used <= DEFAULT_SPARK_USABLE_BYTES,
            "spark{} ledger {:.2} GiB exceeds usable budget",
            args.rank,
            used as f64 / GIB as f64
        );

        let programs_verified = if let Some(pdir) = &args.programs {
            let _ = Magi2ProgramsManifest::load_and_verify(pdir, &[121])?;
            true
        } else {
            false
        };

        tracing::info!(
            rank = args.rank,
            world = args.world,
            heads = ?dev_plan.owned_moe_heads,
            mask = format_args!("0x{:04x}", dev_plan.head_mask),
            nvfp4_gib = format_args!("{:.3}", dev_plan.routed_nvfp4_bytes as f64 / GIB as f64),
            router_mib = format_args!("{:.2}", dev_plan.router_bytes as f64 / MIB as f64),
            spark_attn_mib = format_args!("{:.2}", dev_plan.spark_attn_bytes as f64 / MIB as f64),
            total_arena_gib = format_args!("{:.3}", dev_plan.total_arena_bytes as f64 / GIB as f64),
            ledger_used_gib = format_args!("{:.3}", used as f64 / GIB as f64),
            transport = ?resolved_mode,
            listen = %args.listen,
            "magi2-sparkd single static arena planned (other_bytes=0, packed NVFP4)"
        );

        Arc::new(ProductionSparkHandler {
            info: SparkWorkerInfo {
                rank: args.rank,
                world: args.world,
                head_mask,
                owned_heads,
                owned_attn_q_heads: owned_attn_q,
                owned_attn_kv_heads: owned_attn_kv,
                backend_name: "production_magi2_sparkd".into(),
                transport_mode: resolved_mode,
            },
            arena_plan: dev_plan,
            programs_verified,
            cuda_ops_linked: magi2_dit::cuda_ops::cuda_ops_linked(),
        })
    };

    install_signal_handlers();
    let server = TcpM2afWorkerServer::bind(&args.listen, handler)?;
    eprintln!(
        "magi2-sparkd listening rank={}/{} addr={} transport={:?}",
        args.rank,
        args.world,
        server.local_addr(),
        resolved_mode
    );

    let shutdown = Arc::new(AtomicBool::new(false));
    let shutdown_bridge = Arc::clone(&shutdown);
    let signal_watcher = std::thread::spawn(move || {
        while !shutdown_bridge.load(Ordering::Acquire) {
            if GLOBAL_SHUTDOWN.load(Ordering::Acquire) {
                shutdown_bridge.store(true, Ordering::Release);
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(25));
        }
    });

    let res = server.serve_until(Arc::clone(&shutdown));
    shutdown.store(true, Ordering::Release);
    let _ = signal_watcher.join();
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spark_worker_rejects_invalid_rank_and_missing_checkpoint_in_production() {
        let bad_rank = SparkWorkerArgs {
            rank: 6,
            world: 6,
            listen: "127.0.0.1:0".into(),
            checkpoint: None,
            rtx: 2,
            heads_rtx: 4,
            spark_attn_heads: 0,
            transport: "tcp".into(),
            programs: None,
            device: 0,
            mock_compute: false,
        };
        assert!(run_spark_worker(&bad_rank).is_err());

        let missing_ckpt = SparkWorkerArgs {
            rank: 0,
            world: 6,
            listen: "127.0.0.1:0".into(),
            checkpoint: None,
            rtx: 2,
            heads_rtx: 4,
            spark_attn_heads: 0,
            transport: "tcp".into(),
            programs: None,
            device: 0,
            mock_compute: false,
        };
        let err = run_spark_worker(&missing_ckpt).unwrap_err().to_string();
        assert!(err.contains("--checkpoint"));
    }
}
