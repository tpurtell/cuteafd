use anyhow::{Context, Result};
use clap::FromArgMatches;
use serde::Serialize;
use std::io::IsTerminal;
use std::process::Command;

// Optional allocator instrumentation (2026-10-26): `--features jemalloc`
// replaces glibc so the coordinator's host heap can be measured with jemalloc's
// stats (live vs active vs mapped).  The default build keeps glibc + malloc_tune.
#[cfg(feature = "jemalloc")]
#[global_allocator]
static GLOBAL: tikv_jemallocator::Jemalloc = tikv_jemallocator::Jemalloc;

mod cli;
mod commands;
mod families;
mod shared;
#[cfg(test)]
pub(crate) use cuteafd_daemon_shared::test_support;
use cli::{Cli, Commands};
use commands::bench_rdma::run_bench_rdma;
use commands::bench_rdma_ring::run_bench_rdma_ring;
use commands::bench_remote_arena::run_bench_remote_arena;
use commands::doctor::run_doctor;
use commands::plan::run_plan;
use commands::transport_capabilities::run_transport_capabilities;

#[derive(Debug, Serialize)]
pub(crate) struct Probe {
    pub(crate) ok: bool,
    pub(crate) output: String,
}

fn resolve_vision(
    family: Option<cuteafd_loader_plan::plan::MediaMode>,
    initial: Option<cuteafd_loader_plan::plan::MediaMode>,
) -> cuteafd_loader_plan::plan::MediaMode {
    family.or(initial).unwrap_or(cuteafd_loader_plan::plan::MediaMode::Auto)
}

fn resolve_qwen_vision(
    family: Option<cuteafd_loader_plan::plan::MediaMode>,
    initial: Option<cuteafd_loader_plan::plan::MediaMode>,
) -> cuteafd_loader_plan::plan::MediaMode {
    family.or(initial).unwrap_or(cuteafd_loader_plan::plan::MediaMode::Auto)
}

/// Borrow each media-capable command's options once; resolution and assignment
/// must not diverge between the global API policy and the serving owner.
struct ServeMedia<'a> {
    snapshot: &'a std::path::Path,
    vision: &'a mut cuteafd_loader_plan::plan::MediaMode,
    audio: Option<&'a mut cuteafd_loader_plan::plan::MediaMode>,
}

fn serve_media(command: &mut Commands) -> Option<ServeMedia<'_>> {
    match command {
        Commands::ServeInkling2(args) => Some(ServeMedia { snapshot: &args.snapshot,
            vision: &mut args.vision.vision, audio: None }),
        Commands::ServeInkling2Mini(args) => Some(ServeMedia { snapshot: &args.snapshot,
            vision: &mut args.vision.vision, audio: None }),
        Commands::ServeStep5(args) => Some(ServeMedia { snapshot: &args.snapshot,
            vision: &mut args.vision.vision, audio: None }),
        Commands::ServeMimo(args) => Some(ServeMedia { snapshot: &args.engine.snapshot,
            vision: &mut args.vision, audio: Some(&mut args.audio) }),
        Commands::ServeKimi(args) => Some(ServeMedia { snapshot: &args.snapshot,
            vision: &mut args.media.vision, audio: None }),
        Commands::ServeMinimax(args) => Some(ServeMedia { snapshot: &args.snapshot,
            vision: &mut args.media.vision, audio: None }),
        Commands::ServeHy4f(args) => Some(ServeMedia { snapshot: &args.snapshot,
            vision: &mut args.media.vision, audio: None }),
        Commands::ServeNemoChonk(args) => Some(ServeMedia { snapshot: &args.snapshot,
            vision: &mut args.engine.media.vision, audio: None }),
        Commands::ServeMuseGlimmer(args) => Some(ServeMedia { snapshot: &args.snapshot,
            vision: &mut args.vision.vision, audio: None }),
        Commands::ServeMuse(args) => Some(ServeMedia { snapshot: &args.snapshot,
            vision: &mut args.vision, audio: Some(&mut args.audio) }),
        Commands::ServeQwen4(args) => Some(ServeMedia { snapshot: &args.engine.snapshot,
            vision: &mut args.vision, audio: None }),
        Commands::ServeGlm(args) => Some(ServeMedia { snapshot: &args.engine.snapshot,
            vision: &mut args.vision, audio: None }),
        Commands::ServeGlmf(args) => Some(ServeMedia { snapshot: &args.engine.snapshot,
            vision: &mut args.vision, audio: None }),
        Commands::ServeGlm54(args) => Some(ServeMedia { snapshot: &args.engine.snapshot,
            vision: &mut args.engine.media.vision, audio: None }),
        Commands::ServeLing33(args) => Some(ServeMedia { snapshot: &args.engine.snapshot,
            vision: &mut args.engine.media.vision, audio: None }),
        _ => None,
    }
}

/// Every qualified serve/golden entry stores the bundle before media or engine setup.
fn command_attention(command: &mut Commands) -> Option<(&std::path::Path, &mut cli::CoreViewArgs)> {
    match command {
        Commands::ServeGlmf(args) => Some((&args.engine.snapshot, &mut args.engine.attention)),
        Commands::GlmfGolden(args) => Some((&args.engine.snapshot, &mut args.engine.attention)),
        Commands::ServeGlm54(args) => Some((&args.engine.snapshot, &mut args.engine.attention)),
        Commands::Glm54Golden(args) => Some((&args.engine.snapshot, &mut args.engine.attention)),
        Commands::ServeLing33(args) => Some((&args.engine.snapshot, &mut args.engine.attention)),
        Commands::Ling33Golden(args) => Some((&args.engine.snapshot, &mut args.engine.attention)),
        Commands::ServeGlm(args) => Some((&args.engine.snapshot, &mut args.engine.attention)),
        Commands::GlmGolden(args) => Some((&args.engine.snapshot, &mut args.engine.attention)),
        Commands::ServeKimi(args) => Some((&args.snapshot, &mut args.attention)),
        Commands::KimiGolden(args) => Some((&args.snapshot, &mut args.attention)),
        Commands::MinimaxGolden(args) => Some((&args.snapshot, &mut args.attention)),
        Commands::Inkling2Golden(args) => Some((&args.snapshot, &mut args.attention)),
        Commands::Inkling2MiniGolden(args) => Some((&args.snapshot, &mut args.attention)),
        Commands::Hy4fGolden(args) => Some((&args.snapshot, &mut args.attention)),
        Commands::ServeHy4f(args) => Some((&args.snapshot, &mut args.attention)),
        Commands::Hy4Golden(args) => Some((&args.snapshot, &mut args.attention)),
        Commands::ServeHy4(args) => Some((&args.snapshot, &mut args.attention)),
        Commands::ServeErgo(args) => Some((&args.snapshot, &mut args.attention)),
        Commands::ErgoGolden(args) => Some((&args.snapshot, &mut args.attention)),
        Commands::ServeErnie55f(args) => Some((&args.snapshot, &mut args.attention)),
        Commands::ServeInkling2(args) => Some((&args.snapshot, &mut args.attention)),
        Commands::ServeInkling2Mini(args) => Some((&args.snapshot, &mut args.attention)),
        Commands::ServeMinimax(args) => Some((&args.snapshot, &mut args.attention)),
        Commands::ServeStep5(args) => Some((&args.snapshot, &mut args.attention)),
        Commands::Step5Golden(args) => Some((&args.snapshot, &mut args.attention)),
        Commands::ServeMuseGlimmer(args) => Some((&args.snapshot, &mut args.attention)),
        Commands::MuseGlimmerGolden(args) => Some((&args.snapshot, &mut args.attention)),
        Commands::ServeMuse(args) => Some((&args.snapshot, &mut args.attention)),
        Commands::MuseGolden(args) => Some((&args.engine.snapshot, &mut args.engine.attention)),
        _ => None,
    }
}

fn select_command_attention(command: &mut Commands,
    selected: Option<cuteafd_loader_placement::plan::checkpoint::CheckpointView>) -> Result<()> {
    if let Some((snapshot, attention)) = command_attention(command) {
        let view = match selected {
            Some(view) => {
                anyhow::ensure!(
                    view.snapshot() == snapshot && view.mode() == attention.mode(),
                    "pre-selected checkpoint view ({}, {}) disagrees with parsed CLI arguments ({}, {})",
                    view.snapshot().display(),
                    view.mode(),
                    snapshot.display(),
                    attention.mode()
                );
                view
            }
            None => attention.select(snapshot)?,
        };
        attention.validate_view(&view)?;
        attention.selected_view = Some(view);
    }
    Ok(())
}

fn resolve_command_attention_precision(command: &mut Commands) -> Result<()> {
    let (id, requested) = match command {
        Commands::ServeNative(args) => ("deepseek_v41", &mut args.attention_precision),
        Commands::V41Golden(args) => ("deepseek_v41", &mut args.serve.attention_precision),
        Commands::ServeDsv4(args) => ("deepseek_v4", &mut args.engine.attention_precision),
        Commands::Dsv4Golden(args) => ("deepseek_v4", &mut args.engine.attention_precision),
        Commands::ServeGlm(args) => ("glm5", &mut args.engine.attention.attention_precision),
        Commands::GlmGolden(args) => ("glm5", &mut args.engine.attention.attention_precision),
        Commands::ServeGlmf(args) => ("glm5_flash", &mut args.engine.attention.attention_precision),
        Commands::GlmfGolden(args) => ("glm5_flash", &mut args.engine.attention.attention_precision),
        Commands::ServeGlm54(args) => ("glm54", &mut args.engine.attention.attention_precision),
        Commands::Glm54Golden(args) => ("glm54", &mut args.engine.attention.attention_precision),
        Commands::ServeLing33(args) => ("ling33", &mut args.engine.attention.attention_precision),
        Commands::Ling33Golden(args) => ("ling33", &mut args.engine.attention.attention_precision),
        Commands::ServeMimo(args) => ("mimo_v2", &mut args.engine.attention_precision),
        Commands::MimoGolden(args) => ("mimo_v2", &mut args.engine.attention_precision),
        Commands::ServeQwen4(args) => ("qwen4", &mut args.engine.attention_precision),
        Commands::Qwen4Golden(args) => ("qwen4", &mut args.engine.attention_precision),
        Commands::ServeQwen35(args) => ("qwen3_5", &mut args.attention_precision),
        Commands::Qwen35Golden(args) => ("qwen3_5", &mut args.attention_precision),
        Commands::ServeKimi(args) => ("kimi_k3", &mut args.attention.attention_precision),
        Commands::KimiGolden(args) => ("kimi_k3", &mut args.attention.attention_precision),
        Commands::ServeStep5(args) => ("step5", &mut args.attention.attention_precision),
        Commands::Step5Golden(args) => ("step5", &mut args.attention.attention_precision),
        Commands::ServeMinimax(args) => ("minimax_m3", &mut args.attention.attention_precision),
        Commands::MinimaxGolden(args) => ("minimax_m3", &mut args.attention.attention_precision),
        Commands::ServeMuseGlimmer(args) => ("muse_glimmer", &mut args.attention.attention_precision),
        Commands::MuseGlimmerGolden(args) => ("muse_glimmer", &mut args.attention.attention_precision),
        Commands::ServeMuse(args) => ("muse_spark", &mut args.attention.attention_precision),
        Commands::MuseGolden(args) => ("muse_spark", &mut args.engine.attention.attention_precision),
        Commands::ServeErgo(args) => ("ergo", &mut args.attention.attention_precision),
        Commands::ErgoGolden(args) => ("ergo", &mut args.attention.attention_precision),
        Commands::ServeErnie55f(args) => ("ernie55_flash", &mut args.attention.attention_precision),
        Commands::ServeInkling2(args) => ("inkling2", &mut args.attention.attention_precision),
        Commands::Inkling2Golden(args) => ("inkling2", &mut args.attention.attention_precision),
        Commands::ServeInkling2Mini(args) => ("inkling2_mini", &mut args.attention.attention_precision),
        Commands::Inkling2MiniGolden(args) => ("inkling2_mini", &mut args.attention.attention_precision),
        Commands::Hy4fGolden(args) => ("hy4_flash", &mut args.attention.attention_precision),
        Commands::ServeHy4f(args) => ("hy4_flash", &mut args.attention.attention_precision),
        Commands::Hy4Golden(args) => ("hy4", &mut args.attention.attention_precision),
        Commands::ServeHy4(args) => ("hy4", &mut args.attention.attention_precision),
        _ => return Ok(()),
    };
    let family = cuteafd_loader::plan::family_registry::registry().iter().copied()
        .find(|family| family.id() == id).context("missing attention family descriptor")?;
    let resolved = cuteafd_loader_plan::plan::attention_precision::resolve(family, *requested)?;
    tracing::info!(family = id, requested = %requested, effective = %resolved.mode,
        reason = %resolved.reason, "resolved attention precision");
    *requested = resolved.mode;
    cuteafd_bench::context::set_resolved("attention-precision", resolved.mode.name());
    Ok(())
}

/// Fail closed at daemon startup if `--host-cache-placement spark` /
/// `CUTEAFD_HOST_CACHE_PLACEMENT=spark` or `--kv-tier spark|host-ddr5` / `CUTEAFD_KV_TIER` is
/// passed to any command whose family does not declare the required capabilities (or pairs
/// `KV_TIER=host_ddr5` with `HOST_CACHE_BYTES=0`), or `--prefix-draft on` to one that does not take it.
///
/// Matches `Commands` exhaustively (no wildcard `_` arm) so the compiler forces an explicit
/// decision whenever a new subcommand is added.
fn validate_command_host_cache_placement(command: &Commands) -> Result<()> {
    let prefix_command: Option<(&str, &shared::prefix::PrefixArgs)> = match command {
        Commands::ServeNative(args) => Some(("deepseek_v41", &args.prefix)),
        Commands::V41Golden(args) => Some(("deepseek_v41", &args.serve.prefix)),
        Commands::ServeDsv4(args) => Some(("deepseek_v4", &args.prefix)),
        Commands::ServeGlm(args) => Some(("glm5", &args.prefix)),
        Commands::ServeGlmf(args) => Some(("glm5_flash", &args.prefix)),
        Commands::ServeGlm54(args) => Some(("glm54", &args.engine.prefix)),
        Commands::Glm54Golden(args) => Some(("glm54", &args.engine.prefix)),
        Commands::ServeLing33(args) => Some(("ling33", &args.engine.prefix)),
        Commands::Ling33Golden(args) => Some(("ling33", &args.engine.prefix)),
        Commands::ServeMimo(args) => Some(("mimo_v2", &args.prefix)),
        Commands::ServeQwen4(args) => Some(("qwen4", &args.prefix)),
        Commands::ServeQwen35(args) => Some(("qwen3_5", &args.prefix)),
        Commands::ServeKimi(args) => Some(("kimi_k3", &args.prefix)),
        Commands::ServeStep5(args) => Some(("step5", &args.prefix)),
        Commands::ServeMinimax(args) => Some(("minimax_m3", &args.prefix)),
        Commands::ServeMuseGlimmer(args) => Some(("muse_glimmer", &args.prefix)),
        Commands::ServeMuse(args) => Some(("muse_spark", &args.prefix)),
        Commands::MuseGolden(args) => Some(("muse_spark", &args.engine.prefix)),
        Commands::ServeErgo(args) => Some(("ergo", &args.prefix)),
        Commands::ServeLing3(args) => Some(("ling3", &args.engine.prefix)),
        Commands::Ling3Golden(args) => Some(("ling3", &args.serve.engine.prefix)),
        Commands::ServeNemoChonk(args) => Some(("nemochonk", &args.engine.prefix)),
        Commands::NemoChonkGolden(args) => Some(("nemochonk", &args.serve.engine.prefix)),
        Commands::ServeErnie55f(args) => Some(("ernie55_flash", &args.prefix)),
        Commands::ServeInkling2(args) => Some(("inkling2", &args.prefix)),
        Commands::Inkling2Golden(args) => Some(("inkling2", &args.prefix)),
        Commands::ServeInkling2Mini(args) => Some(("inkling2_mini", &args.prefix)),
        Commands::Inkling2MiniGolden(args) => Some(("inkling2_mini", &args.prefix)),
        Commands::ServeHy4f(args) => Some(("hy4_flash", &args.prefix)),
        Commands::ServeHy4(args) => Some(("hy4", &args.prefix)),
        Commands::ServeLfm3(args) => Some(("lfm3", &args.prefix)),
        // Wrapper commands are resolved into family-specific variants before this check; the
        // remaining commands do not carry `PrefixArgs`.
        Commands::Gateway(_)
        | Commands::Usage(_)
        | Commands::Doctor(_)
        | Commands::Plan(_)
        | Commands::Fabric(_)
        | Commands::ProgramsCheck(_)
        | Commands::Serve(_)
        | Commands::Golden(_)
        | Commands::Dsv4Golden(_)
        | Commands::GlmGolden(_)
        | Commands::Lfm3Golden(_)
        | Commands::MimoGolden(_)
        | Commands::GlmfGolden(_)
        | Commands::Qwen4Golden(_)
        | Commands::Qwen35Golden(_)
        | Commands::Step5Golden(_)
        | Commands::KimiGolden(_)
        | Commands::MinimaxGolden(_)
        | Commands::Hy4fGolden(_)
        | Commands::Hy4Golden(_)
        | Commands::ErgoGolden(_)
        | Commands::MuseGlimmerGolden(_)
        | Commands::Expertd(_)
        | Commands::Bench(_)
        | Commands::BenchRdma(_)
        | Commands::BenchRdmaRing(_)
        | Commands::BenchRemoteArena(_)
        | Commands::TransportCapabilities(_) => None,
    };
    if let Some((family, prefix)) = prefix_command {
        let caps = shared::prefix::FamilyPrefixCapabilities::for_family(family);
        let context = format!("family {family}");
        prefix.check_spark_placement(caps, &context)?;
        prefix.check_kv_tier(caps, family, &context)?;
        if prefix.kv_tier.into_mode().is_enabled() {
            if matches!(
                command,
                Commands::Glm54Golden(_) | Commands::NemoChonkGolden(_) | Commands::Ling33Golden(_)
            ) {
                anyhow::bail!(
                    "KV_TIER={} is not supported for golden identity commands on {context}; \
                     golden runs do not attach KvTierRuntime (use --kv-tier off) (#1521)",
                    prefix.kv_tier.into_mode().label()
                );
            }
            if let Commands::ServeNemoChonk(args) = command {
                if args.engine.mtp.is_some_and(|n| n > 0) {
                    anyhow::bail!(
                        "KV_TIER={} for {context} does not yet support native MTP pooled draft \
                         pages; pass --mtp 0 (or use --kv-tier off) (#1521)",
                        prefix.kv_tier.into_mode().label()
                    );
                }
            }
            if let Commands::ServeQwen4(args) = command {
                if args.engine.mtp > 0 {
                    anyhow::bail!(
                        "KV_TIER={} for {context} does not yet support native MTP drafter KV \
                         arenas; pass --mtp 0 (or use cold DFlash2 / --kv-tier off) (#1521)",
                        prefix.kv_tier.into_mode().label()
                    );
                }
                if args.prefix.prefix_draft == cuteafd_core::prefix::PrefixDraft::On {
                    anyhow::bail!(
                        "KV_TIER={} for {context} does not yet support --prefix-draft on \
                         (warm DFlash2 prefix rings are not vaulted; use --prefix-draft off or --kv-tier off) (#1521)",
                        prefix.kv_tier.into_mode().label()
                    );
                }
                if args.api.sidecar.elastic_vmm_config().enabled {
                    anyhow::bail!(
                        "KV_TIER={} for {context} cannot combine with ELASTIC_VMM=on \
                         (use ELASTIC_VMM=off or --kv-tier off) (#1521)",
                        prefix.kv_tier.into_mode().label()
                    );
                }
            }
            if let Commands::ServeLfm3(args) = command {
                if args.api.sidecar.elastic_vmm_config().enabled {
                    anyhow::bail!(
                        "KV_TIER={} for {context} cannot combine with ELASTIC_VMM=on \
                         (use ELASTIC_VMM=off or --kv-tier off) (#1521)",
                        prefix.kv_tier.into_mode().label()
                    );
                }
            }
        }
        if prefix.kv_tier.into_mode().uses_spark() {
            let spark_peers = match command {
                Commands::ServeHy4(args) => Some(args.peers.len()),
                Commands::ServeHy4f(args) => Some(args.peers.len()),
                Commands::ServeMinimax(args) => Some(args.peers.len()),
                Commands::ServeGlm54(args) => Some(args.engine.peers.len()),
                Commands::ServeLing33(args) => Some(args.engine.peers.len()),
                Commands::ServeNemoChonk(args) => Some(args.peers.len()),
                Commands::ServeQwen4(args) => Some(
                    if args.engine.local_experts || args.engine.shared_only {
                        0
                    } else {
                        args.engine
                            .peers
                            .as_deref()
                            .map_or(0, |p| p.split(',').filter(|s| !s.is_empty()).count())
                    },
                ),
                _ => None,
            };
            if let Some(0) = spark_peers {
                anyhow::bail!(
                    "KV_TIER={} for {context} requires at least one Spark peer (--peers) for \
                     #1519 Spark KV vaults (got 0 peers; use --kv-tier host-ddr5 or --kv-tier off)",
                    prefix.kv_tier.into_mode().label()
                );
            }
        }
        prefix.check_prefix_draft(family)?;
    }
    Ok(())
}

/// Extract opt-in in-process sidecar configuration, family ID, and host-cache placement
/// from any serving command. Matches `Commands` exhaustively so adding a new serve command
/// automatically wires in-process sidecar, elastic VMM allowlist, and `--gateway` validation.
fn command_api_args(
    command: &Commands,
) -> Option<(
    &shared::api::ApiArgs,
    &'static str,
    cuteafd_core::remote_arena::HostCachePlacementMode,
)> {
    match command {
        Commands::ServeNative(args) => Some((&args.api, "deepseek_v41", args.prefix.host_cache_placement.into_mode())),
        Commands::ServeDsv4(args) => Some((&args.api, "deepseek_v4", args.prefix.host_cache_placement.into_mode())),
        Commands::ServeGlm(args) => Some((&args.api, "glm5", args.prefix.host_cache_placement.into_mode())),
        Commands::ServeGlmf(args) => Some((&args.api, "glm5_flash", args.prefix.host_cache_placement.into_mode())),
        Commands::ServeGlm54(args) => Some((&args.api, "glm54", args.engine.prefix.host_cache_placement.into_mode())),
        Commands::ServeLing33(args) => Some((&args.api, "ling33", args.engine.prefix.host_cache_placement.into_mode())),
        Commands::ServeMimo(args) => Some((&args.api, "mimo_v2", args.prefix.host_cache_placement.into_mode())),
        Commands::ServeQwen4(args) => Some((&args.api, "qwen4", args.prefix.host_cache_placement.into_mode())),
        Commands::ServeQwen35(args) => Some((&args.api, "qwen3_5", args.prefix.host_cache_placement.into_mode())),
        Commands::ServeKimi(args) => Some((&args.api, "kimi_k3", args.prefix.host_cache_placement.into_mode())),
        Commands::ServeStep5(args) => Some((&args.api, "step5", args.prefix.host_cache_placement.into_mode())),
        Commands::ServeMinimax(args) => Some((&args.api, "minimax_m3", args.prefix.host_cache_placement.into_mode())),
        Commands::ServeMuseGlimmer(args) => Some((&args.api, "muse_glimmer", args.prefix.host_cache_placement.into_mode())),
        Commands::ServeMuse(args) => Some((&args.api, "muse_spark", args.prefix.host_cache_placement.into_mode())),
        Commands::ServeErgo(args) => Some((&args.api, "ergo", args.prefix.host_cache_placement.into_mode())),
        Commands::ServeLing3(args) => Some((&args.api, "ling3", args.engine.prefix.host_cache_placement.into_mode())),
        Commands::ServeNemoChonk(args) => Some((&args.api, "nemochonk", args.engine.prefix.host_cache_placement.into_mode())),
        Commands::ServeErnie55f(args) => Some((&args.api, "ernie55_flash", args.prefix.host_cache_placement.into_mode())),
        Commands::ServeInkling2(args) => Some((&args.api, "inkling2", args.prefix.host_cache_placement.into_mode())),
        Commands::ServeInkling2Mini(args) => Some((&args.api, "inkling2_mini", args.prefix.host_cache_placement.into_mode())),
        Commands::ServeHy4f(args) => Some((&args.api, "hy4_flash", args.prefix.host_cache_placement.into_mode())),
        Commands::ServeHy4(args) => Some((&args.api, "hy4", args.prefix.host_cache_placement.into_mode())),
        Commands::ServeLfm3(args) => Some((&args.api, "lfm3", args.prefix.host_cache_placement.into_mode())),
        Commands::Gateway(_)
        | Commands::Usage(_)
        | Commands::Doctor(_)
        | Commands::Plan(_)
        | Commands::Fabric(_)
        | Commands::ProgramsCheck(_)
        | Commands::Serve(_)
        | Commands::Golden(_)
        | Commands::V41Golden(_)
        | Commands::Dsv4Golden(_)
        | Commands::GlmGolden(_)
        | Commands::Lfm3Golden(_)
        | Commands::MimoGolden(_)
        | Commands::GlmfGolden(_)
        | Commands::Glm54Golden(_)
        | Commands::Ling33Golden(_)
        | Commands::Qwen4Golden(_)
        | Commands::Qwen35Golden(_)
        | Commands::Step5Golden(_)
        | Commands::KimiGolden(_)
        | Commands::MinimaxGolden(_)
        | Commands::Inkling2Golden(_)
        | Commands::Inkling2MiniGolden(_)
        | Commands::Hy4fGolden(_)
        | Commands::Hy4Golden(_)
        | Commands::ErgoGolden(_)
        | Commands::Ling3Golden(_)
        | Commands::NemoChonkGolden(_)
        | Commands::MuseGlimmerGolden(_)
        | Commands::MuseGolden(_)
        | Commands::Expertd(_)
        | Commands::Bench(_)
        | Commands::BenchRdma(_)
        | Commands::BenchRdmaRing(_)
        | Commands::BenchRemoteArena(_)
        | Commands::TransportCapabilities(_) => None,
    }
}

/// True when a serving command launches a 2-GPU paired TP2 coordinator so
/// co-resident single-GPU owners (in-process sidecar + local media encoders)
/// share a process-wide [`shared::gpu_turn::GpuTurn`]. Returns `false` on
/// 1-GPU launches (zero overhead). Matches `Commands` exhaustively.
fn command_is_paired_rtx(command: &Commands) -> bool {
    match command {
        Commands::ServeNative(args) => args.rtx_gpus > 1,
        Commands::ServeDsv4(args) => args.engine.split_device.is_some(),
        Commands::ServeGlm(args) => args.engine.split_device.is_some(),
        Commands::ServeGlmf(args) => args.engine.split_device.is_some(),
        Commands::ServeGlm54(args) => args.engine.split_device.is_some(),
        Commands::ServeLing33(args) => args.engine.split_device.is_some(),
        Commands::ServeMimo(args) => args.engine.split_device.is_some(),
        Commands::ServeQwen4(args) => args.engine.split_device.is_some(),
        Commands::ServeQwen35(args) => args.split_device.is_some(),
        Commands::ServeKimi(args) => args.split_device.is_some(),
        Commands::ServeStep5(args) => args.split_device.is_some(),
        Commands::ServeMinimax(args) => args.split_device.is_some(),
        Commands::ServeMuseGlimmer(args) => args.split_device.is_some(),
        Commands::ServeMuse(args) => args.split_device.is_some(),
        Commands::ServeErgo(args) => args.split_device.is_some(),
        Commands::ServeLing3(args) => args.engine.split_device.is_some(),
        Commands::ServeNemoChonk(args) => args.engine.split_device.is_some(),
        Commands::ServeErnie55f(args) => args.split_device.is_some(),
        Commands::ServeInkling2(args) => args.split_device.is_some(),
        Commands::ServeInkling2Mini(_) => false,
        Commands::ServeLfm3(args) => args.split_device.is_some(),
        Commands::ServeHy4f(args) => args.split_device.is_some(),
        Commands::ServeHy4(args) => args.split_device.is_some(),
        Commands::Gateway(_)
        | Commands::Usage(_)
        | Commands::Doctor(_)
        | Commands::Plan(_)
        | Commands::Fabric(_)
        | Commands::ProgramsCheck(_)
        | Commands::Serve(_)
        | Commands::Golden(_)
        | Commands::V41Golden(_)
        | Commands::Dsv4Golden(_)
        | Commands::GlmGolden(_)
        | Commands::Lfm3Golden(_)
        | Commands::MimoGolden(_)
        | Commands::GlmfGolden(_)
        | Commands::Glm54Golden(_)
        | Commands::Ling33Golden(_)
        | Commands::Qwen4Golden(_)
        | Commands::Qwen35Golden(_)
        | Commands::Step5Golden(_)
        | Commands::KimiGolden(_)
        | Commands::MinimaxGolden(_)
        | Commands::Inkling2Golden(_)
        | Commands::Inkling2MiniGolden(_)
        | Commands::Hy4fGolden(_)
        | Commands::Hy4Golden(_)
        | Commands::ErgoGolden(_)
        | Commands::Ling3Golden(_)
        | Commands::NemoChonkGolden(_)
        | Commands::MuseGlimmerGolden(_)
        | Commands::MuseGolden(_)
        | Commands::Expertd(_)
        | Commands::Bench(_)
        | Commands::BenchRdma(_)
        | Commands::BenchRdmaRing(_)
        | Commands::BenchRemoteArena(_)
        | Commands::TransportCapabilities(_) => false,
    }
}

fn resolve_serve_media(command: &mut Commands, vision: cuteafd_loader_plan::plan::MediaMode,
    audio: cuteafd_loader_plan::plan::MediaMode) -> Result<(cuteafd_loader_plan::plan::MediaMode, cuteafd_loader_plan::plan::MediaMode)> {
    use cuteafd_loader_plan::plan::MediaMode;
    if let Commands::ServeQwen4(args) = command {
        // Direct daemon invocations can also resolve Auto to Off on a text-only
        // checkpoint. Save intent before resolving the checkpoint media policy.
        families::qwen4::serve::requested_vision_off(vision, args.requested_vision)?;
        args.requested_vision.get_or_insert(vision);
    }
    // Once selected, a missing view is an error, never permission to reopen defaults.
    let selected = command_attention(command).map(|(_, attention)| {
        attention.selected_view.as_ref().context("media requires its selected checkpoint view")?.config()
    }).transpose()?;
    if matches!(command, Commands::ServeErnie55f(_)) {
        anyhow::ensure!(matches!(vision, MediaMode::Auto | MediaMode::Off) && matches!(audio, MediaMode::Auto | MediaMode::Off),
            "ERNIE has no media execution owner; use --vision auto|off and --audio auto|off");
        return Ok((MediaMode::Off, MediaMode::Off));
    }
    if matches!(command, Commands::ServeQwen35(_)) {
        // No dense Qwen tower is qualified: automatic media serves text, explicit placement refuses.
        anyhow::ensure!(matches!(vision, MediaMode::Auto | MediaMode::Off) && matches!(audio, MediaMode::Auto | MediaMode::Off),
            "dense Qwen has no qualified media execution; use --vision auto|off and --audio auto|off");
        return Ok((MediaMode::Off, MediaMode::Off));
    }
    let Some(options) = serve_media(command) else {
        anyhow::ensure!(matches!(audio, MediaMode::Auto | MediaMode::Off),
            "explicit audio placement requires a media-capable serve command");
        return Ok((vision, MediaMode::Off));
    };
    let config = match selected {
        Some(config) => config,
        None if vision != MediaMode::Off || audio != MediaMode::Off => {
            let name = cuteafd_loader_placement::plan::checkpoint::plain_config_name(options.snapshot);
            cuteafd_loader_io::read_json_file(&options.snapshot.join(name))?
        }
        None => serde_json::Value::Null,
    };
    let vision = if vision == MediaMode::Off { vision } else {
        match config
            .get("vision_config")
            .or_else(|| config.get("vision_encoder"))
            .filter(|value| !value.is_null())
        {
            Some(config) => {
                anyhow::ensure!(config.is_object(), "vision config must be an object");
                vision
            }
            None if vision == MediaMode::Auto => MediaMode::Off,
            None => anyhow::bail!("checkpoint has no bundled vision tower"),
        }
    };
    let audio = cuteafd_loader_plan::plan::resolve_audio_config(audio, options.snapshot, &config)?;
    anyhow::ensure!(options.audio.is_some() || audio == MediaMode::Off,
        "this serve command has no bundled audio execution owner");
    *options.vision = vision;
    if let Some(target) = options.audio { *target = audio; }
    Ok((vision, audio))
}

#[cfg(test)]
mod media_defaults_tests {
    use super::{resolve_qwen_vision, resolve_vision};
    use cuteafd_loader_plan::plan::MediaMode;

    #[test]
    fn glm_golden_help_lists_logit_dump_for_sealed_runner() {
        use clap::CommandFactory;
        let mut command = super::cli::Cli::command();
        let golden = command.find_subcommand_mut("glm-golden").unwrap();
        assert!(golden.render_long_help().to_string().contains("--save-logits"));
    }

    #[test]
    fn mapped_table_backend_selector_is_removed() {
        use clap::Parser;
        for backend in ["mmap", "uring", "mincore-routed"] {
            let error = super::cli::Cli::try_parse_from([
                "cuteafd", "--table-backend", backend, "plan", "/model",
            ]).unwrap_err();
            assert_eq!(error.kind(), clap::error::ErrorKind::UnknownArgument);
        }
    }

    #[test]
    fn absent_daemon_image_cap_keeps_native_family_defaults() {
        use clap::Parser;
        use cuteafd_loader_io::{media::ImageFamily, media::ProcessorConfig};
        let cli=super::cli::Cli::try_parse_from(["cuteafd","plan","/model"]).unwrap();
        assert_eq!(cli.max_image_tokens,None);
        for (family,expected) in [(ImageFamily::Kimi,16698),(ImageFamily::MiniMax,576)] {
            let config=ProcessorConfig::for_family(family);
            assert_eq!(config.resolved_span_cap(cli.max_image_tokens.map(|n|n as usize)).unwrap(),expected);
        }
        let explicit=super::cli::Cli::try_parse_from(["cuteafd","--max-image-tokens","512","plan","/model"]).unwrap();
        for family in [ImageFamily::Kimi,ImageFamily::MiniMax] {
            assert_eq!(ProcessorConfig::for_family(family).resolved_span_cap(explicit.max_image_tokens.map(|n|n as usize)).unwrap(),512);
        }
    }

    #[test]
    fn planner_audio_defaults_auto_and_preserves_global_off() {
        use clap::Parser;
        let cli = super::cli::Cli::try_parse_from(["cuteafd", "plan", "/model"]).unwrap();
        let super::cli::Commands::Plan(args) = cli.command else { panic!("expected planner"); };
        assert_eq!(args.audio, MediaMode::Auto);
        let cli = super::cli::Cli::try_parse_from(["cuteafd", "plan", "/model", "--audio", "off"]).unwrap();
        assert_eq!(cli.audio, Some(MediaMode::Off));
    }

    #[test]
    fn qualified_qwen_vision_defaults_auto_and_preserves_overrides() {
        assert_eq!(resolve_qwen_vision(None, None), MediaMode::Auto);
        assert_eq!(resolve_qwen_vision(None, Some(MediaMode::Off)), MediaMode::Off);
        assert_eq!(resolve_qwen_vision(None, Some(MediaMode::Auto)), MediaMode::Auto);
        assert_eq!(resolve_qwen_vision(Some(MediaMode::Off), Some(MediaMode::Auto)), MediaMode::Off);
        assert_eq!(resolve_qwen_vision(Some(MediaMode::Spark(Some(0))), None), MediaMode::Spark(Some(0)));
    }

    #[test]
    fn qwen_direct_cli_defaults_auto_and_resolves_explicit_off() {
        use clap::Parser;
        use super::cli::{Cli, Commands};
        let base = ["cuteafd", "serve-qwen4", "--snapshot", "/model", "--native-lib", "/native.so"];
        let defaults = Cli::try_parse_from(base).unwrap();
        let Commands::ServeQwen4(args) = defaults.command else { panic!("expected Qwen serving"); };
        assert_eq!(args.vision, MediaMode::Auto);
        assert_eq!(resolve_qwen_vision(defaults.vision, None), MediaMode::Auto);
        let off = Cli::try_parse_from(base.into_iter().chain(["--vision", "off"])).unwrap();
        assert_eq!(resolve_qwen_vision(off.vision, None), MediaMode::Off);
    }

    fn media_command(name: &str, snapshot: &std::path::Path) -> super::Commands {
        use clap::Parser;
        let mut command = super::cli::Cli::try_parse_from(["cuteafd", name, "--snapshot", snapshot.to_str().unwrap(),
            "--native-lib", "/native.so"]).unwrap().command;
        super::select_command_attention(&mut command, None).unwrap();
        command
    }

    #[test]
    fn core_views_have_explicit_cli_and_no_old_flags() -> anyhow::Result<()> {
        use clap::Parser;
        for view in ["original", "k6-compact", "k8-compact", "fp8-compact"] {
            super::cli::Cli::try_parse_from(["cuteafd", "plan", "/not-read", "--core-view", view])?;
        }
        assert!(super::cli::Cli::try_parse_from(["cuteafd", "plan", "/not-read", "--core-view", "compact"]).is_err());
        Ok(())
    }

    #[test]
    fn qwen_direct_vision_auto_fallback_preserves_bucket_intent() -> anyhow::Result<()> {
        let text = tempfile::tempdir()?;
        std::fs::write(text.path().join("config.json"), r#"{"model_type":"qwen4_exp"}"#)?;
        let mut command = media_command("serve-qwen4", text.path());
        assert_eq!(super::resolve_serve_media(&mut command, MediaMode::Auto, MediaMode::Off)?,
            (MediaMode::Off, MediaMode::Off));
        let super::cli::Commands::ServeQwen4(args) = command else { unreachable!() };
        assert_eq!(args.vision, MediaMode::Off);
        assert_eq!(args.requested_vision, Some(MediaMode::Auto));
        assert!(!super::families::qwen4::serve::requested_vision_off(args.vision, args.requested_vision)?);
        Ok(())
    }

    #[test]
    fn checkpoint_media_resolution_is_uniform_for_mimo_muse_and_text_only_qwen() -> anyhow::Result<()> {
        use cuteafd_loader::plan::testing;
        use cuteafd_loader_plan::plan::resolve_audio;
        let bundled = tempfile::tempdir()?;
        testing::write_muse_media_snapshot(bundled.path(), &[]);
        let text = tempfile::tempdir()?;
        std::fs::write(text.path().join("config.json"), r#"{"model_type":"qwen4_exp"}"#)?;
        for name in ["serve-mimo", "serve-muse", "serve-qwen4", "serve-glmf"] {
            for (snapshot, present) in [(bundled.path(), true), (text.path(), false)] {
                for mode in [MediaMode::Auto, MediaMode::Rtx(Some(0)), MediaMode::Spark(Some(0)), MediaMode::Off] {
                    let mut command = media_command(name, snapshot);
                    let result = super::resolve_serve_media(&mut command, mode, mode);
                    let owns_audio = super::serve_media(&mut command).unwrap().audio.is_some();
                    if (present && owns_audio) || mode == MediaMode::Off || (!present && mode == MediaMode::Auto) {
                        let expected = if present { mode } else { MediaMode::Off };
                        assert_eq!(result?, (expected, expected), "{name}: {mode:?}");
                        let options = super::serve_media(&mut command).unwrap();
                        assert_eq!(*options.vision, expected);
                        if let Some(audio) = options.audio { assert_eq!(*audio, expected); }
                    } else {
                        assert!(result.is_err(), "{name}: {mode:?} must not silently disable explicit media");
                    }
                }
                // A vision-only command can still serve its bundled image tower.
                let mut command = media_command(name, snapshot);
                let expected = if present { MediaMode::Auto } else { MediaMode::Off };
                assert_eq!(super::resolve_serve_media(&mut command, MediaMode::Auto, MediaMode::Off)?,
                    (expected, MediaMode::Off));
                if owns_audio_command(name) {
                    assert_eq!(resolve_audio(MediaMode::Auto, snapshot)?,
                        super::resolve_serve_media(&mut command, MediaMode::Off, MediaMode::Auto)?.1);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn nemochonk_media_resolution_reads_params_json_vision_encoder() -> anyhow::Result<()> {
        let with_vision = tempfile::tempdir()?;
        std::fs::write(
            with_vision.path().join("params.json"),
            r#"{"dim":3072,"vision_encoder":{"hidden_size":1024}}"#,
        )?;
        let text_only = tempfile::tempdir()?;
        std::fs::write(text_only.path().join("params.json"), r#"{"dim":3072}"#)?;

        for mode in [MediaMode::Auto, MediaMode::Rtx(Some(0)), MediaMode::Spark(Some(0)), MediaMode::Off] {
            let mut cmd = media_command("serve-nemochonk", with_vision.path());
            assert_eq!(
                super::resolve_serve_media(&mut cmd, mode, MediaMode::Auto)?,
                (mode, MediaMode::Off)
            );
            let super::cli::Commands::ServeNemoChonk(args) = cmd else { unreachable!() };
            assert_eq!(args.engine.media.vision, mode);
        }
        // Explicit audio fails closed on NemoChonk.
        let mut audio_cmd = media_command("serve-nemochonk", with_vision.path());
        assert!(super::resolve_serve_media(&mut audio_cmd, MediaMode::Auto, MediaMode::Rtx(Some(0))).is_err());

        // Checkpoint without vision_encoder degrades Auto->Off and refuses explicit vision.
        let mut cmd = media_command("serve-nemochonk", text_only.path());
        assert_eq!(
            super::resolve_serve_media(&mut cmd, MediaMode::Auto, MediaMode::Off)?,
            (MediaMode::Off, MediaMode::Off)
        );
        let mut cmd = media_command("serve-nemochonk", text_only.path());
        assert!(super::resolve_serve_media(&mut cmd, MediaMode::Rtx(Some(0)), MediaMode::Off).is_err());
        Ok(())
    }

    /// Ling-3.3's tower follows `--vision` in front of `serve` too, and is off for a checkpoint without one.
    #[test]
    fn ling33_media_resolution_sets_the_tower_that_the_engine_plans() -> anyhow::Result<()> {
        let (bundled, text) = (tempfile::tempdir()?, tempfile::tempdir()?);
        std::fs::write(bundled.path().join("config.json"), r#"{"model_type":"bailing_hybrid","vision_config":{"depth":28}}"#)?;
        std::fs::write(text.path().join("config.json"), r#"{"model_type":"bailing_hybrid"}"#)?;
        let planned = |command: super::Commands| {
            let super::Commands::ServeLing33(args) = command else { unreachable!() };
            args.engine.media.vision
        };
        for mode in [MediaMode::Auto, MediaMode::Rtx(Some(0)), MediaMode::Spark(Some(0)), MediaMode::Off] {
            let mut command = media_command("serve-ling33", bundled.path());
            assert_eq!(super::resolve_serve_media(&mut command, mode, MediaMode::Auto)?, (mode, MediaMode::Off));
            assert_eq!(planned(command), mode);
        }
        let mut command = media_command("serve-ling33", text.path());
        assert_eq!(super::resolve_serve_media(&mut command, MediaMode::Auto, MediaMode::Auto)?, (MediaMode::Off, MediaMode::Off));
        assert_eq!(planned(command), MediaMode::Off);
        assert!(super::resolve_serve_media(&mut media_command("serve-ling33", text.path()), MediaMode::Rtx(Some(0)), MediaMode::Off).is_err());
        // What the launcher passes behind the command reaches the same place.
        for name in ["serve-glm54", "serve-ling33"] {
            let matches = super::commands::family::command().try_get_matches_from(["cuteafd", name, "--snapshot", "/model",
                "--native-lib", "/native.so", "--vision", "off"])?;
            let cli = <super::Cli as clap::FromArgMatches>::from_arg_matches(&matches)?;
            assert_eq!(cli.vision, Some(MediaMode::Off), "{name}");
        }
        Ok(())
    }

    fn owns_audio_command(name: &str) -> bool { matches!(name, "serve-mimo" | "serve-muse") }

    #[test]
    fn dense_qwen_never_enables_media_input_and_refuses_explicit_placement() -> anyhow::Result<()> {
        use clap::Parser;
        let mut command = super::cli::Cli::try_parse_from(["cuteafd", "serve-qwen35", "--snapshot", "/not-read",
            "--native-lib", "/native.so"])?.command;
        for vision in [MediaMode::Auto, MediaMode::Off] {
            for audio in [MediaMode::Auto, MediaMode::Off] {
                assert_eq!(super::resolve_serve_media(&mut command, vision, audio)?, (MediaMode::Off, MediaMode::Off));
            }
        }
        for explicit in [MediaMode::Rtx(Some(0)), MediaMode::Spark(Some(0))] {
            assert!(super::resolve_serve_media(&mut command, explicit, MediaMode::Off).is_err());
            assert!(super::resolve_serve_media(&mut command, MediaMode::Off, explicit).is_err());
        }
        Ok(())
    }

    #[test]
    fn declared_mimo_rvq_errors_and_off_bypass_match_shared_resolver() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        for audio_config in [serde_json::json!({"audio_channels":20}),
            serde_json::json!({"model_type":"unknown_audio"})] {
            std::fs::write(dir.path().join("config.json"),
                serde_json::json!({"model_type":"mimo_v2", "hidden_size":4096,
                    "vision_config":{}, "audio_config":audio_config}).to_string())?;
            for mode in [MediaMode::Auto, MediaMode::Rtx(Some(0)), MediaMode::Spark(Some(0))] {
                let expected = cuteafd_loader_plan::plan::resolve_audio(mode, dir.path()).unwrap_err().to_string();
                for name in ["serve-mimo", "serve-muse"] {
                    let mut command = media_command(name, dir.path());
                    let actual = super::resolve_serve_media(&mut command, MediaMode::Off, mode).unwrap_err();
                    assert_eq!(actual.to_string(), expected);
                }
            }
            let mut command = media_command("serve-mimo", dir.path());
            assert_eq!(super::resolve_serve_media(&mut command, MediaMode::Off, MediaMode::Off)?,
                (MediaMode::Off, MediaMode::Off));
        }
        Ok(())
    }

    #[test]
    fn glimmer_snapshot_dispatch_and_bundled_vision() -> anyhow::Result<()> {
        use super::commands::family::{resolve, FamilyArgs, Kind};
        use clap::Parser;
        let snapshot = "/mnt/sparknest/hf-home/hub/models--meta-models--Muse-Glimmer-1.5-30B/snapshots/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa";
        assert!(std::path::Path::new(snapshot).is_dir(), "missing Glimmer checkpoint at {snapshot}");
        let resolved = resolve(Kind::Serve, FamilyArgs { family: None, args: [
            "--snapshot", snapshot, "--native-lib", "/native.so", "--attention-precision", "bf16",
            "--embedding-placement", "gpu", "--draft-policy", "off", "--decode-rows", "128",
        ].into_iter().map(str::to_owned).collect() })?.unwrap();
        assert_eq!(resolved.argv[1], "serve-muse-glimmer");
        let mut command = super::cli::Cli::try_parse_from(resolved.argv)?.command;
        super::select_command_attention(&mut command, resolved.view)?;
        super::resolve_command_attention_precision(&mut command)?;
        assert_eq!(super::resolve_serve_media(&mut command, MediaMode::Auto, MediaMode::Auto)?,
            (MediaMode::Auto, MediaMode::Off));
        assert_eq!(super::resolve_serve_media(&mut command, MediaMode::Off, MediaMode::Auto)?,
            (MediaMode::Off, MediaMode::Off));
        let golden = resolve(Kind::Golden, FamilyArgs { family: None, args: [
            "--snapshot", snapshot, "--check-headers", "--attention-precision", "bf16",
            "--batch-widths", "17,64",
        ].into_iter().map(str::to_owned).collect() })?.unwrap();
        assert_eq!(golden.argv[1], "muse-glimmer-golden");
        let mut golden_cmd = super::cli::Cli::try_parse_from(golden.argv)?.command;
        super::select_command_attention(&mut golden_cmd, golden.view)?;
        super::resolve_command_attention_precision(&mut golden_cmd)?;
        super::validate_command_host_cache_placement(&golden_cmd)?;
        Ok(())
    }

    #[test]
    fn qualified_vision_defaults_auto_and_preserves_explicit_off() {
        assert_eq!(resolve_vision(None, None), MediaMode::Auto);
        assert_eq!(resolve_vision(None, Some(MediaMode::Off)), MediaMode::Off);
        assert_eq!(resolve_vision(Some(MediaMode::Off), Some(MediaMode::Auto)), MediaMode::Off);
        assert_eq!(resolve_vision(Some(MediaMode::Spark(Some(0))), None), MediaMode::Spark(Some(0)));
    }

    #[test]
    fn non_v41_commands_fail_closed_on_spark_host_cache_placement() -> anyhow::Result<()> {
        use clap::Parser;
        // Both V4.1 commands (`serve-native` and `v41-golden`) accept `spark` at startup validation.
        for v41_argv in [
            vec![
                "cuteafd",
                "serve-native",
                "--snapshot",
                "/model",
                "--native-lib",
                "/native.so",
                "--host-cache-placement",
                "spark",
            ],
            vec![
                "cuteafd",
                "v41-golden",
                "--snapshot",
                "/model",
                "--native-lib",
                "/native.so",
                "--golden",
                "/golden",
                "--host-cache-placement",
                "spark",
            ],
        ] {
            let v41 = super::cli::Cli::try_parse_from(v41_argv)?.command;
            super::validate_command_host_cache_placement(&v41)?;
        }

        // Every non-V4.1 serve AND golden command that flattens `PrefixArgs` MUST reject `spark`
        // fail-closed (naming its expected family) while accepting `auto` and `local`.
        let local_only_cases: Vec<(&str, &str, Vec<&str>)> = vec![
            ("serve-dsv4", "deepseek_v4", vec![]),
            ("serve-glm", "glm5", vec![]),
            ("serve-glmf", "glm5_flash", vec![]),
            ("serve-glm54", "glm54", vec![]),
            ("glm54-golden", "glm54", vec![]),
            ("serve-ling33", "ling33", vec![]),
            ("ling33-golden", "ling33", vec![]),
            ("serve-mimo", "mimo_v2", vec![]),
            ("serve-qwen4", "qwen4", vec![]),
            ("serve-qwen35", "qwen3_5", vec![]),
            ("serve-kimi", "kimi_k3", vec![]),
            ("serve-step5", "step5", vec![]),
            ("serve-minimax", "minimax_m3", vec![]),
            ("serve-muse-glimmer", "muse_glimmer", vec![]),
            ("serve-muse", "muse_spark", vec![]),
            ("muse-golden", "muse_spark", vec!["--golden", "/golden"]),
            ("serve-ergo", "ergo", vec![]),
            ("serve-ernie55f", "ernie55_flash", vec![]),
            ("serve-inkling2", "inkling2", vec![]),
            (
                "inkling2-golden",
                "inkling2",
                vec!["--tokens", "/tokens.json", "--save-logits", "/logits"],
            ),
            ("serve-inkling2-mini", "inkling2_mini", vec![]),
            (
                "inkling2-mini-golden",
                "inkling2_mini",
                vec!["--tokens", "/tokens.json", "--save-logits", "/logits"],
            ),
            ("serve-hy4f", "hy4_flash", vec![]),
            ("serve-hy4", "hy4", vec![]),
            ("serve-lfm3", "lfm3", vec![]),
            ("serve-nemochonk", "nemochonk", vec![]),
            ("nemochonk-golden", "nemochonk", vec!["--check-headers"]),
        ];
        for (sub, expected_family, extra) in local_only_cases {
            let mut spark_argv = vec![
                "cuteafd",
                sub,
                "--snapshot",
                "/model",
                "--native-lib",
                "/native.so",
                "--host-cache-placement",
                "spark",
            ];
            spark_argv.extend_from_slice(&extra);
            let spark_cmd = super::cli::Cli::try_parse_from(spark_argv)?.command;
            let err = super::validate_command_host_cache_placement(&spark_cmd)
                .expect_err(&format!("{sub} must reject --host-cache-placement spark"));
            let msg = format!("{err:#}");
            assert!(
                msg.contains("supports_spark_kv_vault")
                    && msg.contains(&format!("family {expected_family}")),
                "{sub}: expected family {expected_family} rejection, got {msg}"
            );

            for ok_mode in ["auto", "local"] {
                let mut ok_argv = vec![
                    "cuteafd",
                    sub,
                    "--snapshot",
                    "/model",
                    "--native-lib",
                    "/native.so",
                    "--host-cache-placement",
                    ok_mode,
                ];
                ok_argv.extend_from_slice(&extra);
                let ok_cmd = super::cli::Cli::try_parse_from(ok_argv)?.command;
                super::validate_command_host_cache_placement(&ok_cmd)?;
            }
        }
        Ok(())
    }

    #[test]
    fn an_explicit_prefix_draft_is_refused_by_families_that_do_not_take_it() -> anyhow::Result<()> {
        use clap::Parser;
        let check = |sub: &str, value: &str| -> anyhow::Result<()> {
            let command = super::cli::Cli::try_parse_from(["cuteafd", sub, "--snapshot", "/model", "--native-lib", "/native.so",
                "--prefix-draft", value])?.command;
            super::validate_command_host_cache_placement(&command)
        };
        for (sub, family, takes) in [("serve-glmf", "glm5_flash", true), ("serve-mimo", "mimo_v2", true), ("serve-qwen4", "qwen4", true),
            ("serve-lfm3", "lfm3", false), ("serve-ergo", "ergo", false), ("serve-glm", "glm5", false), ("serve-kimi", "kimi_k3", false)] {
            for value in ["auto", "off"] { check(sub, value)?; }
            match check(sub, "on") {
                Ok(()) => assert!(takes, "{sub}"),
                Err(error) => assert!(!takes && error.to_string().contains(&format!("family {family} does not take it")), "{sub}: {error:#}"),
            }
        }
        Ok(())
    }

    #[test]
    fn kv_tier_startup_validation_defaults_off_and_fails_closed_for_unopted_commands() -> anyhow::Result<()> {
        use clap::Parser;
        // Exhaustive coverage of ALL 23 serving families' CLI commands!
        let commands: Vec<(&str, &str, Vec<&str>)> = vec![
            ("serve-native", "deepseek_v41", vec![]),
            ("v41-golden", "deepseek_v41", vec!["--golden", "/golden"]),
            ("serve-dsv4", "deepseek_v4", vec![]),
            ("serve-ergo", "ergo", vec![]),
            ("serve-ernie55f", "ernie55_flash", vec![]),
            ("serve-glm", "glm5", vec![]),
            ("serve-glmf", "glm5_flash", vec![]),
            ("serve-glm54", "glm54", vec![]),
            ("serve-hy4", "hy4", vec![]),
            ("serve-hy4f", "hy4_flash", vec![]),
            ("serve-inkling2", "inkling2", vec![]),
            ("serve-inkling2-mini", "inkling2_mini", vec![]),
            ("serve-kimi", "kimi_k3", vec![]),
            ("serve-lfm3", "lfm3", vec![]),
            ("serve-ling3", "ling3", vec![]),
            ("serve-ling33", "ling33", vec![]),
            ("serve-mimo", "mimo_v2", vec![]),
            ("serve-minimax", "minimax_m3", vec![]),
            ("serve-muse-glimmer", "muse_glimmer", vec![]),
            ("serve-muse", "muse_spark", vec![]),
            ("serve-nemochonk", "nemochonk", vec![]),
            ("serve-qwen35", "qwen3_5", vec![]),
            ("serve-qwen4", "qwen4", vec![]),
            ("serve-step5", "step5", vec![]),
        ];
        for (sub, expected_family, extra) in commands {
            let desc = cuteafd_core::prefix::family_kv_tier_descriptor(expected_family)
                .unwrap_or_else(|| panic!("missing descriptor for {expected_family}"));

            // Default (`--kv-tier off`) ALWAYS succeeds for every family.
            let mut off_argv = vec!["cuteafd", sub, "--snapshot", "/model", "--native-lib", "/native.so"];
            off_argv.extend_from_slice(&extra);
            let off_cmd = super::cli::Cli::try_parse_from(off_argv)?.command;
            super::validate_command_host_cache_placement(&off_cmd)?;

            // Explicit `spark` and `spark-ddr5` / `spark_ddr5` match the declarative 23-family
            // catalog: Spark-capable families pass startup validation with Spark peers (and
            // positive HOST_CACHE_BYTES for spark-ddr5) while failing closed with 0 Spark peers
            // or HOST_CACHE_BYTES=0; all other families fail closed at startup!
            for mode in ["spark", "spark-ddr5", "spark_ddr5"] {
                let mut spark_argv = vec![
                    "cuteafd", sub, "--snapshot", "/model", "--native-lib", "/native.so",
                    "--kv-tier", mode,
                ];
                if expected_family == "nemochonk" {
                    spark_argv.extend(["--host-cache-bytes", "auto"]);
                }
                spark_argv.extend_from_slice(&extra);
                let spark_cmd = super::cli::Cli::try_parse_from(spark_argv)?.command;
                if desc.supports_kv_tier_spark {
                    // Without --peers, Spark modes MUST fail closed at startup.
                    let no_peer_err = super::validate_command_host_cache_placement(&spark_cmd)
                        .expect_err(&format!("{sub} --kv-tier {mode} with 0 peers must fail closed"));
                    assert!(
                        format!("{no_peer_err:#}").contains("Spark peer"),
                        "{sub} --kv-tier {mode}: {no_peer_err:#}"
                    );
                    // With Spark peers, succeeds (with positive HOST_CACHE_BYTES for spark-ddr5 / mark-bearing).
                    let mut with_peers_argv = vec![
                        "cuteafd", sub, "--snapshot", "/model", "--native-lib", "/native.so",
                        "--kv-tier", mode, "--peers", "10.55.0.1:19441",
                    ];
                    if expected_family == "nemochonk" {
                        with_peers_argv.extend(["--host-cache-bytes", "auto"]);
                    }
                    with_peers_argv.extend_from_slice(&extra);
                    let with_peers_cmd = super::cli::Cli::try_parse_from(with_peers_argv)?.command;
                    super::validate_command_host_cache_placement(&with_peers_cmd)?;
                    if mode != "spark" || desc.requires_host_mark_budget {
                        let mut zero_argv = vec![
                            "cuteafd", sub, "--snapshot", "/model", "--native-lib", "/native.so",
                            "--kv-tier", mode, "--peers", "10.55.0.1:19441",
                            "--host-cache-bytes", "0",
                        ];
                        zero_argv.extend_from_slice(&extra);
                        let zero_cmd = super::cli::Cli::try_parse_from(zero_argv)?.command;
                        let zero_err = super::validate_command_host_cache_placement(&zero_cmd)
                            .expect_err(&format!("{sub} --kv-tier {mode} --host-cache-bytes 0 must fail closed"));
                        assert!(format!("{zero_err:#}").contains("HOST_CACHE_BYTES"), "{zero_err:#}");
                    } else {
                        // Mark-free pure `--kv-tier spark` accepts `--host-cache-bytes 0`!
                        let mut zero_argv = vec![
                            "cuteafd", sub, "--snapshot", "/model", "--native-lib", "/native.so",
                            "--kv-tier", "spark", "--peers", "10.55.0.1:19441",
                            "--host-cache-bytes", "0",
                        ];
                        zero_argv.extend_from_slice(&extra);
                        let zero_cmd = super::cli::Cli::try_parse_from(zero_argv)?.command;
                        super::validate_command_host_cache_placement(&zero_cmd)?;
                    }
                } else {
                    let spark_err = super::validate_command_host_cache_placement(&spark_cmd)
                        .expect_err(&format!("{sub} --kv-tier {mode} must fail closed"));
                    let spark_msg = format!("{spark_err:#}");
                    assert!(
                        spark_msg.contains("supports_kv_tier_serving")
                            && spark_msg.contains(&format!("family {expected_family}")),
                        "{sub} --kv-tier {mode}: unexpected error {spark_msg}"
                    );
                }
            }

            // Explicit `host-ddr5` / `host_ddr5` / `ddr5` matches the declarative 23-family catalog:
            // supported mark-free families pass startup check with positive HOST_CACHE_BYTES and
            // fail closed on HOST_CACHE_BYTES=0; all other families fail closed at startup!
            for mode in ["host-ddr5", "host_ddr5", "ddr5"] {
                let mut argv = vec![
                    "cuteafd", sub, "--snapshot", "/model", "--native-lib", "/native.so",
                    "--kv-tier", mode,
                ];
                if expected_family == "nemochonk" {
                    argv.extend(["--host-cache-bytes", "auto"]);
                }
                argv.extend_from_slice(&extra);
                let cmd = super::cli::Cli::try_parse_from(argv)?.command;
                if desc.supports_kv_tier_host_ddr5 {
                    super::validate_command_host_cache_placement(&cmd)?;
                    let mut zero_argv = vec![
                        "cuteafd", sub, "--snapshot", "/model", "--native-lib", "/native.so",
                        "--kv-tier", mode, "--host-cache-bytes", "0",
                    ];
                    zero_argv.extend_from_slice(&extra);
                    let zero_cmd = super::cli::Cli::try_parse_from(zero_argv)?.command;
                    let zero_err = super::validate_command_host_cache_placement(&zero_cmd)
                        .expect_err(&format!("{sub} --kv-tier {mode} --host-cache-bytes 0 must fail closed"));
                    assert!(format!("{zero_err:#}").contains("HOST_CACHE_BYTES"), "{zero_err:#}");
                } else {
                    let err = super::validate_command_host_cache_placement(&cmd)
                        .expect_err(&format!("{sub} --kv-tier {mode} must fail closed"));
                    let msg = format!("{err:#}");
                    assert!(
                        msg.contains("supports_kv_tier_serving")
                            && msg.contains(&format!("family {expected_family}")),
                        "{sub} --kv-tier {mode}: unexpected error {msg}"
                    );
                }
            }
        }
        // `serve-nemochonk` defaults `--host-cache-bytes 0`, so omitting it fails closed under
        // enabled KV_TIER; passing `--host-cache-bytes auto` + `--mtp 3` fails closed on MTP,
        // while `--host-cache-bytes auto --mtp 0` succeeds cleanly.
        for mode in ["spark", "spark-ddr5", "host-ddr5"] {
            let mut default_host_argv = vec![
                "cuteafd", "serve-nemochonk", "--snapshot", "/model", "--native-lib", "/native.so",
                "--kv-tier", mode,
            ];
            if mode != "host-ddr5" {
                default_host_argv.extend(["--peers", "10.55.0.1:19441"]);
            }
            let default_host_cmd = super::cli::Cli::try_parse_from(default_host_argv)?.command;
            let default_host_err = super::validate_command_host_cache_placement(&default_host_cmd)
                .expect_err("serve-nemochonk default HOST_CACHE_BYTES=0 must fail closed under enabled KV_TIER");
            assert!(format!("{default_host_err:#}").contains("HOST_CACHE_BYTES"), "{default_host_err:#}");

            let mut argv = vec![
                "cuteafd", "serve-nemochonk", "--snapshot", "/model", "--native-lib", "/native.so",
                "--kv-tier", mode, "--host-cache-bytes", "auto", "--mtp", "3",
            ];
            if mode != "host-ddr5" {
                argv.extend(["--peers", "10.55.0.1:19441"]);
            }
            let bad = super::cli::Cli::try_parse_from(argv)?.command;
            let err = super::validate_command_host_cache_placement(&bad)
                .expect_err("serve-nemochonk --mtp 3 with enabled KV_TIER must fail closed");
            assert!(format!("{err:#}").contains("#1521") && format!("{err:#}").contains("MTP"), "{err:#}");

            let mut ok_argv = vec![
                "cuteafd", "serve-nemochonk", "--snapshot", "/model", "--native-lib", "/native.so",
                "--kv-tier", mode, "--host-cache-bytes", "auto", "--mtp", "0",
            ];
            if mode != "host-ddr5" {
                ok_argv.extend(["--peers", "10.55.0.1:19441"]);
            }
            let ok_cmd = super::cli::Cli::try_parse_from(ok_argv)?.command;
            super::validate_command_host_cache_placement(&ok_cmd)?;
        }

        // `serve-qwen4` fails closed on native MTP (`--mtp > 0`), warm DFlash2
        // (`--qwen4-moe-prefix-draft`), and `--local-experts` under Spark modes; cold DFlash2
        // or `--mtp 0` succeeds cleanly.
        for mode in ["spark", "spark-ddr5", "host-ddr5"] {
            let mut mtp_argv = vec![
                "cuteafd", "serve-qwen4", "--snapshot", "/model", "--native-lib", "/native.so",
                "--kv-tier", mode, "--mtp", "3",
            ];
            if mode != "host-ddr5" {
                mtp_argv.extend(["--peers", "10.55.0.1:19441"]);
            }
            let mtp_cmd = super::cli::Cli::try_parse_from(mtp_argv)?.command;
            let mtp_err = super::validate_command_host_cache_placement(&mtp_cmd)
                .expect_err("serve-qwen4 --mtp 3 with enabled KV_TIER must fail closed");
            assert!(format!("{mtp_err:#}").contains("#1521") && format!("{mtp_err:#}").contains("MTP"), "{mtp_err:#}");

            let mut warm_argv = vec![
                "cuteafd", "serve-qwen4", "--snapshot", "/model", "--native-lib", "/native.so",
                "--kv-tier", mode, "--prefix-draft", "on",
            ];
            if mode != "host-ddr5" {
                warm_argv.extend(["--peers", "10.55.0.1:19441"]);
            }
            let warm_cmd = super::cli::Cli::try_parse_from(warm_argv)?.command;
            let warm_err = super::validate_command_host_cache_placement(&warm_cmd)
                .expect_err("serve-qwen4 --prefix-draft on with enabled KV_TIER must fail closed");
            assert!(format!("{warm_err:#}").contains("#1521"), "{warm_err:#}");
        }
        let qwen_local_spark = super::cli::Cli::try_parse_from([
            "cuteafd", "serve-qwen4", "--snapshot", "/model", "--native-lib", "/native.so",
            "--kv-tier", "spark", "--local-experts",
        ])?.command;
        assert!(super::validate_command_host_cache_placement(&qwen_local_spark).is_err());

        // Review #5437 [IMPORTANT #4]: golden commands must reject enabled `--kv-tier` up front
        // before probing devices or loading weights (they do not attach `KvTierRuntime`).
        for (golden_sub, extra) in [
            ("glm54-golden", vec!["--peers", "10.55.0.1:19441"]),
            ("nemochonk-golden", vec!["--peers", "10.55.0.1:19441", "--host-cache-bytes", "auto", "--mtp", "0"]),
            ("ling33-golden", vec!["--peers", "10.55.0.1:19441"]),
        ] {
            for mode in ["spark", "spark-ddr5", "host-ddr5"] {
                let mut argv = vec![
                    "cuteafd", golden_sub, "--snapshot", "/model", "--native-lib", "/native.so",
                    "--kv-tier", mode,
                ];
                argv.extend_from_slice(&extra);
                let cmd = super::cli::Cli::try_parse_from(argv)?.command;
                let err = super::validate_command_host_cache_placement(&cmd)
                    .expect_err(&format!("{golden_sub} --kv-tier {mode} must fail closed up front"));
                let msg = format!("{err:#}");
                assert!(msg.contains("golden") && msg.contains("--kv-tier off"), "{golden_sub} {mode}: {msg}");
            }
            let mut off_argv = vec![
                "cuteafd", golden_sub, "--snapshot", "/model", "--native-lib", "/native.so",
                "--kv-tier", "off",
            ];
            off_argv.extend_from_slice(&extra);
            let off_cmd = super::cli::Cli::try_parse_from(off_argv)?.command;
            super::validate_command_host_cache_placement(&off_cmd)?;
        }
        Ok(())
    }

    #[test]
    fn sidecar_cli_flags_parse_across_primary_serve_commands_and_refuse_serve_lfm3() -> anyhow::Result<()> {
        use clap::Parser;
        for sub in ["serve-native", "serve-qwen4", "serve-hy4f", "serve-glmf"] {
            let cmd = super::cli::Cli::try_parse_from([
                "cuteafd",
                sub,
                "--snapshot",
                "/model",
                "--native-lib",
                "/native.so",
                "--sidecar-lfm3-snapshot",
                "/lfm3",
                "--sidecar-lfm3-pool-tokens",
                "131072",
                "--sidecar-lfm3-max-sequences",
                "8",
                "--sidecar-lfm3-alias",
                "claude-haiku-*",
            ])?
            .command;
            let (api, family, host_placement) =
                super::command_api_args(&cmd).expect("serve command exposes api/sidecar args");
            assert_ne!(family, "lfm3");
            assert!(api.sidecar.enabled());
            api.validate_sidecar_cpu_for_family(family, host_placement)?;
        }

        let gateway_off = super::cli::Cli::try_parse_from([
            "cuteafd",
            "serve-glmf",
            "--snapshot",
            "/model",
            "--native-lib",
            "/native.so",
            "--gateway",
            "off",
            "--sidecar-lfm3-snapshot",
            "/lfm3",
        ])?
        .command;
        let (api_off, family_off, host_off) = super::command_api_args(&gateway_off).unwrap();
        assert!(
            api_off.validate_sidecar_cpu_for_family(family_off, host_off).is_err(),
            "--gateway off must refuse attaching an LFM3 sidecar"
        );

        let lfm3_cmd = super::cli::Cli::try_parse_from([
            "cuteafd",
            "serve-lfm3",
            "--snapshot",
            "/lfm3",
            "--native-lib",
            "/native.so",
            "--sidecar-lfm3-snapshot",
            "/lfm3",
        ])?
        .command;
        let (api, family, host) = super::command_api_args(&lfm3_cmd).unwrap();
        assert_eq!(family, "lfm3");
        assert!(
            api.validate_sidecar_cpu_for_family(family, host).is_err(),
            "serve-lfm3 must refuse attaching an LFM3 sidecar"
        );

        let asr_cmd = super::cli::Cli::try_parse_from([
            "cuteafd",
            "serve-glmf",
            "--snapshot",
            "/model",
            "--native-lib",
            "/native.so",
            "--sidecar-asr-snapshot",
            "/asr",
        ])?
        .command;
        let (asr_api, asr_family, asr_host) = super::command_api_args(&asr_cmd).unwrap();
        assert_ne!(asr_family, "lfm3");
        assert!(asr_api.sidecar.asr_enabled());
        assert_eq!(asr_api.sidecar.asr_pool_tokens, 8_192);
        assert_eq!(asr_api.sidecar.asr_max_new_tokens, 4_096);
        asr_api.validate_sidecar_cpu_for_family(asr_family, asr_host)?;

        // Paired-RTX detection enables shared GpuTurn ONLY on 2-GPU primaries.
        let v41_1gpu = super::cli::Cli::try_parse_from([
            "cuteafd", "serve-native", "--snapshot", "/model", "--native-lib", "/native.so", "--rtx-gpus", "1",
        ])?.command;
        assert!(!super::command_is_paired_rtx(&v41_1gpu));
        let v41_2gpu = super::cli::Cli::try_parse_from([
            "cuteafd", "serve-native", "--snapshot", "/model", "--native-lib", "/native.so", "--rtx-gpus", "2",
        ])?.command;
        assert!(super::command_is_paired_rtx(&v41_2gpu));
        for sub in [
            "serve-dsv4",
            "serve-glm",
            "serve-glmf",
            "serve-glm54",
            "serve-ling33",
            "serve-mimo",
            "serve-qwen4",
            "serve-qwen35",
            "serve-kimi",
            "serve-step5",
            "serve-minimax",
            "serve-muse-glimmer",
            "serve-muse",
            "serve-ergo",
            "serve-ling3",
            "serve-nemochonk",
            "serve-ernie55f",
            "serve-inkling2",
            "serve-hy4f",
            "serve-hy4",
            "serve-lfm3",
        ] {
            let single = super::cli::Cli::try_parse_from([
                "cuteafd", sub, "--snapshot", "/model", "--native-lib", "/native.so",
            ])?.command;
            assert!(!super::command_is_paired_rtx(&single), "{sub} 1-GPU must not enable GpuTurn");
            let paired = super::cli::Cli::try_parse_from([
                "cuteafd", sub, "--snapshot", "/model", "--native-lib", "/native.so", "--split-device", "1",
            ])?.command;
            assert!(super::command_is_paired_rtx(&paired), "{sub} TP2 must enable GpuTurn");
        }
        let mini_1gpu = super::cli::Cli::try_parse_from([
            "cuteafd", "serve-inkling2-mini", "--snapshot", "/model", "--native-lib", "/native.so",
        ])?.command;
        assert!(!super::command_is_paired_rtx(&mini_1gpu));

        // Process-level CUDA_MODULE_LOADING=EAGER enforcement (Review #4739 Important 3 &
        // Review #4745): gated strictly on parsed serving commands with an enabled sidecar
        // (or admitted `ELASTIC_VMM=on`) via `command_api_args(&command)`, so non-serving
        // commands (`doctor`, `gateway`, `plan`, `usage`, goldens) are untouched even with
        // inherited `CUTEAFD_SIDECAR_*` + `CUDA_MODULE_LOADING=LAZY`.
        let no_env = |_: &str| None;
        let lazy_env = |k: &str| (k == "CUDA_MODULE_LOADING").then(|| "LAZY".to_owned());
        let eager_env = |k: &str| (k == "CUDA_MODULE_LOADING").then(|| "EAGER".to_owned());
        let plain_serve = super::cli::Cli::try_parse_from([
            "cuteafd", "serve-glmf", "--snapshot", "/model", "--native-lib", "/native.so",
        ])?
        .command;
        assert_eq!(
            super::resolve_sidecar_cuda_module_loading(&plain_serve, no_env)?,
            super::SidecarCudaLoadingAction::NotApplicable
        );
        assert_eq!(
            super::resolve_sidecar_cuda_module_loading(&plain_serve, lazy_env)?,
            super::SidecarCudaLoadingAction::NotApplicable
        );
        for argv in [
            vec![
                "cuteafd", "serve-glmf", "--snapshot", "/model", "--native-lib", "/native.so",
                "--sidecar-lfm3-snapshot", "/lfm3",
            ],
            vec![
                "cuteafd", "serve-glmf", "--snapshot", "/model", "--native-lib", "/native.so",
                "--sidecar-lfm3-snapshot=/lfm3",
            ],
            vec![
                "cuteafd", "serve-glmf", "--snapshot", "/model", "--native-lib", "/native.so",
                "--sidecar-asr-snapshot", "/asr",
            ],
            vec![
                "cuteafd", "serve-qwen35", "--snapshot", "/model", "--native-lib", "/native.so",
                "--sidecar-asr-snapshot=/asr",
            ],
            vec![
                "cuteafd", "serve-lfm3", "--snapshot", "/model", "--native-lib", "/native.so",
                "--sidecar-asr-snapshot", "/asr",
            ],
            vec![
                "cuteafd", "serve-glmf", "--snapshot", "/model", "--native-lib", "/native.so",
                "--sidecar-tts-snapshot", "/tts",
            ],
            vec![
                "cuteafd", "serve-lfm3", "--snapshot", "/model", "--native-lib", "/native.so",
                "--sidecar-tts-snapshot", "/tts",
            ],
            vec![
                "cuteafd", "serve-qwen4", "--snapshot", "/model", "--native-lib", "/native.so",
                "--elastic-vmm", "on",
            ],
            vec![
                "cuteafd", "serve-qwen4", "--snapshot", "/model", "--native-lib", "/native.so",
                "--sidecar-lfm3-snapshot", "/lfm3", "--elastic-vmm", "on",
            ],
        ] {
            let cmd = super::cli::Cli::try_parse_from(&argv)?.command;
            assert_eq!(
                super::resolve_sidecar_cuda_module_loading(&cmd, no_env)?,
                super::SidecarCudaLoadingAction::SetEager,
                "{argv:?}"
            );
            assert_eq!(
                super::resolve_sidecar_cuda_module_loading(&cmd, |k| (k == "CUDA_MODULE_LOADING").then(|| "".to_owned()))?,
                super::SidecarCudaLoadingAction::SetEager,
                "{argv:?}"
            );
            assert_eq!(
                super::resolve_sidecar_cuda_module_loading(&cmd, eager_env)?,
                super::SidecarCudaLoadingAction::AlreadyEager,
                "{argv:?}"
            );
            assert_eq!(
                super::resolve_sidecar_cuda_module_loading(&cmd, |k| (k == "CUDA_MODULE_LOADING").then(|| "eager".to_owned()))?,
                super::SidecarCudaLoadingAction::AlreadyEager,
                "{argv:?}"
            );
            for bad in ["LAZY", "lazy", "Lazy", "bogus"] {
                let err = super::resolve_sidecar_cuda_module_loading(&cmd, |k| (k == "CUDA_MODULE_LOADING").then(|| bad.to_owned()))
                    .expect_err("explicit LAZY/invalid with sidecar must fail closed");
                assert!(format!("{err:#}").contains("CUDA_MODULE_LOADING"), "{bad}: {err:#}");
            }
        }
        // Non-serving commands (`doctor`, `gateway`, `plan`, `usage`, `glmf-golden`) never
        // trigger EAGER enforcement even when inherited env vars set `CUDA_MODULE_LOADING=LAZY`
        // and `CUTEAFD_SIDECAR_*`.
        let env_sidecar_lazy = |k: &str| match k {
            "CUTEAFD_SIDECAR_LFM3_SNAPSHOT" | "CUTEAFD_SIDECAR_ASR_SNAPSHOT" => Some("/sidecar".to_owned()),
            "CUDA_MODULE_LOADING" => Some("LAZY".to_owned()),
            _ => None,
        };
        for non_serve in [
            vec!["cuteafd", "doctor"],
            vec![
                "cuteafd",
                "gateway",
                "--model",
                "m",
                "--upstream-url",
                "http://127.0.0.1:8000",
            ],
            vec!["cuteafd", "plan", "/model"],
            vec!["cuteafd", "usage", "export-csv"],
            vec!["cuteafd", "glmf-golden", "--snapshot", "/model", "--native-lib", "/native.so", "--golden", "/golden"],
        ] {
            let cmd = super::cli::Cli::try_parse_from(&non_serve)?.command;
            assert!(super::command_api_args(&cmd).is_none(), "{non_serve:?}");
            assert_eq!(
                super::resolve_sidecar_cuda_module_loading(&cmd, env_sidecar_lazy)?,
                super::SidecarCudaLoadingAction::NotApplicable,
                "{non_serve:?} must not fail on inherited sidecar + LAZY env"
            );
        }
        // `serve-lfm3` itself rejects attaching an LFM3 sidecar in `validate_sidecar_cpu(true)`.
        assert_eq!(
            super::resolve_sidecar_cuda_module_loading(&lfm3_cmd, lazy_env)?,
            super::SidecarCudaLoadingAction::NotApplicable
        );

        // Source-contract audit (Review #4739 Blocker 1 & #4736 #5): every TP2 serving family
        // in `command_is_paired_rtx` either wires `process_paired_turn` directly or delegates
        // to the shared `qwen::scheduler::schedule` (which wires `process_paired_turn`).
        let crates = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let custom_loops = [
            "cuteafd-family-deepseek-v41/src/families/deepseek_v41/v41_native_serve/scheduler.rs",
            "cuteafd-family-deepseek-v4/src/families/deepseek_v4/serve.rs",
            "cuteafd-family-glm5/src/families/glm5/serve.rs",
            "cuteafd-family-glm5-flash/src/families/glm5_flash/serve.rs",
            "cuteafd-family-mimo-v2/src/families/mimo_v2/serve.rs",
            "cuteafd-daemon-shared/src/shared/qwen/scheduler.rs",
        ];
        let strip_line_comments = |block: &str| -> String {
            block
                .lines()
                .map(|line| line.split("//").next().unwrap_or(line))
                .collect::<Vec<_>>()
                .join("\n")
        };
        for rel in custom_loops {
            let src = std::fs::read_to_string(crates.join(rel))?;
            assert!(
                src.contains("process_paired_turn") && src.contains("SchedulerMedia::new("),
                "{rel} must wire process_paired_turn() via SchedulerMedia"
            );
            // Review #4813 #4: GLM, GLM Flash, and MiMo must not skip attaching
            // `process_paired_turn` on 1-card P2P fallback (`engine.ranks() == 1`).
            assert!(
                !src.contains("(engine.ranks() > 1)\n            .then(crate::shared::gpu_turn::process_paired_turn)"),
                "{rel} must attach process_paired_turn even on 1-card P2P fallback"
            );
            // Review #4813 #1 + Review #4844: structural single-offer contract across all
            // 6 scheduler loops (top-of-loop idle/prefill gating, prefill round, pre-decode).
            // Anchor directly on `crate::shared::api::run_scheduler(||` (never blind
            // `split("\n#[cfg(test)]")`, which truncates files with helper tests above `serve`).
            let is_v41 = rel.contains("deepseek_v41");
            let is_glmf = rel.contains("glm5_flash");
            assert_eq!(
                src.matches("crate::shared::api::run_scheduler(||").count(),
                1,
                "{rel} must have exactly one production run_scheduler(|| loop"
            );
            let run_sched = src
                .split_once("crate::shared::api::run_scheduler(||")
                .unwrap_or_else(|| panic!("{rel} missing run_scheduler(||"))
                .1;
            let loop_body = run_sched
                .split_once("loop {")
                .unwrap_or_else(|| panic!("{rel} missing main loop {{"))
                .1;
            let prologue = strip_line_comments(
                loop_body
                    .split_once("cuteafd_transport::health::failure_reason()")
                    .unwrap_or_else(|| panic!("{rel} missing health check after loop prologue"))
                    .0,
            );
            assert_eq!(
                prologue.matches("offer()?").count(),
                1,
                "{rel} loop prologue must contain exactly 1 top-of-loop offer()?: {prologue}"
            );
            let before_top_offer = prologue.split("offer()?").next().unwrap();
            let top_guard = before_top_offer
                .rsplit_once("if ")
                .unwrap_or_else(|| panic!("{rel} top-of-loop offer() must be inside an `if` guard: {prologue}"))
                .1;
            if is_v41 {
                assert!(
                    prologue.contains("!r.stalled")
                        && top_guard.contains("!has_runnable_decode")
                        && top_guard.contains("!prefills.due("),
                    "{rel} top-of-loop offer() must gate on both runnable decode and due prefill: {prologue}"
                );
            } else {
                assert!(
                    top_guard.contains("active.is_empty()")
                        && top_guard.contains("prefills.is_empty()")
                        && !prologue.contains("if active.is_empty() {"),
                    "{rel} top-of-loop offer() must gate on active.is_empty() && prefills.is_empty(): {prologue}"
                );
            }

            let after_prefill_start = loop_body
                .split_once("if prefills.due(")
                .unwrap_or_else(|| panic!("{rel} missing `if prefills.due(`"))
                .1;
            let (prefill_block_raw, after_settle) = after_prefill_start
                .split_once("prefills.settle(")
                .unwrap_or_else(|| panic!("{rel} missing `prefills.settle(`"));
            let prefill_block = strip_line_comments(prefill_block_raw);
            assert!(
                prefill_block.contains("turn.prefill_excluded()"),
                "{rel} prefill round must pass turn.prefill_excluded()"
            );
            if is_v41 {
                assert_eq!(
                    prefill_block.matches("offer(").count(),
                    0,
                    "{rel} V4.1 prefill round must not issue outer wrapper offer() calls on top of unit-level offers: {prefill_block}"
                );
            } else if is_glmf {
                assert_eq!(
                    prefill_block.matches("offer(").count(),
                    0,
                    "{rel} prefill round delegates chunk/group offers to prefill_chunk/prefill_group"
                );
                let chunk_fn = strip_line_comments(
                    src.split_once("\nfn prefill_chunk")
                        .expect("glmf prefill_chunk")
                        .1
                        .split_once("\nfn draft_context_end")
                        .expect("glmf prefill_chunk end")
                        .0,
                );
                assert_eq!(chunk_fn.matches("offer()?").count(), 1, "{rel} prefill_chunk must offer once");
                let group_fn = strip_line_comments(
                    src.split_once("\nfn prefill_group")
                        .expect("glmf prefill_group")
                        .1
                        .split_once("\n/// Each member's outcome")
                        .expect("glmf prefill_group end")
                        .0,
                );
                assert_eq!(group_fn.matches("(cx.offer)()").count(), 1, "{rel} prefill_group must offer once");
            } else {
                let before_round_call = prefill_block
                    .split("turn.prefill_excluded()")
                    .next()
                    .unwrap();
                assert_eq!(
                    before_round_call.matches("offer(").count(),
                    0,
                    "{rel} must not call offer() before entering prefill round: {before_round_call}"
                );
                assert_eq!(
                    prefill_block.matches("offer(").count(),
                    2,
                    "{rel} prefill round must offer once in packed-group path and once in singleton path"
                );
            }

            let decode_marker = if is_v41 { "P::decode_round(" } else { "lanes.run_one(" };
            let pre_decode = strip_line_comments(
                after_settle
                    .split_once(decode_marker)
                    .unwrap_or_else(|| panic!("{rel} missing {decode_marker} after prefills.settle"))
                    .0,
            );
            assert_eq!(
                pre_decode.matches("offer()?").count(),
                1,
                "{rel} must offer exactly once before decode submission"
            );
        }
        // Review #4844: DeepSeek V4.1 unit-level single-offer contract across all prefill executors.
        {
            let v41_sched = std::fs::read_to_string(
                crates.join("cuteafd-family-deepseek-v41/src/families/deepseek_v41/v41_native_serve/scheduler.rs"),
            )?;
            let packed_fn = strip_line_comments(
                v41_sched
                    .split_once("fn prefill_packed_admissions")
                    .expect("v41 prefill_packed_admissions")
                    .1
                    .split_once("\n#[cfg(test)]")
                    .expect("v41 prefill_packed_admissions end")
                    .0,
            );
            assert_eq!(
                packed_fn.matches("turn.offer(").count(),
                1,
                "v41 prefill_packed_admissions must offer once per packed group"
            );

            let v41_target = std::fs::read_to_string(
                crates.join("cuteafd-family-deepseek-v41/src/families/deepseek_v41/v41_native_serve/prefill_target.rs"),
            )?;
            let exec_fn = strip_line_comments(
                v41_target
                    .split_once("fn execute_v41_unit")
                    .expect("v41 execute_v41_unit")
                    .1
                    .split_once("\n/// Critical-path")
                    .expect("v41 execute_v41_unit end")
                    .0,
            );
            assert_eq!(
                exec_fn.matches("exec.offer_turn()?;").count(),
                2,
                "v41 execute_v41_unit must offer once for standalone DecoderReplay and once for inline DecoderReplay"
            );
            let step_exec = v41_target
                .split_once("impl<'a, P: PrefillTarget<'a>, C: DraftChain<'a>> V41Executor for V41PrefillStep")
                .expect("v41 V41PrefillStep V41Executor impl")
                .1
                .split_once("\n/// The prefill slots")
                .expect("v41 V41PrefillStep V41Executor end")
                .0;
            let part_fn = strip_line_comments(
                step_exec
                    .split_once("fn run_encoder_part(")
                    .expect("v41 run_encoder_part")
                    .1
                    .split_once("fn run_encoder_stream(")
                    .expect("v41 run_encoder_stream")
                    .0,
            );
            assert_eq!(part_fn.matches("self.offer_turn()?;").count(), 1, "v41 run_encoder_part must offer once");
            let stream_fn = strip_line_comments(
                step_exec
                    .split_once("fn run_encoder_stream(")
                    .expect("v41 run_encoder_stream")
                    .1
                    .split_once("fn run_decoder_replay(")
                    .expect("v41 run_decoder_replay")
                    .0,
            );
            assert_eq!(stream_fn.matches("turn.offer(").count(), 1, "v41 run_encoder_stream must offer once per call");

            let v41_serve = std::fs::read_to_string(
                crates.join("cuteafd-family-deepseek-v41/src/families/deepseek_v41/v41_native_serve.rs"),
            )?;
            let prefill_fn = strip_line_comments(
                v41_serve
                    .split_once("fn prefill<'a, P: PrefillTarget<'a>")
                    .expect("v41 fn prefill")
                    .1
                    .split_once("\n/// Rows of a decode lane's")
                    .expect("v41 fn prefill end")
                    .0,
            );
            assert!(
                !prefill_fn.contains("run_to_end_yielding("),
                "v41 fn prefill must use run_to_end() instead of run_to_end_yielding() to avoid double-offering with unit executors"
            );
            assert_eq!(
                prefill_fn.matches("turn.offer(").count(),
                1,
                "v41 fn prefill must offer only inside cold_step.decode (encoder/continuation units offer themselves)"
            );
            let cont_fn = strip_line_comments(
                v41_serve
                    .split_once("fn prefill_continuation<'a")
                    .expect("v41 prefill_continuation")
                    .1
                    .split_once("\n#[cfg(test)]")
                    .expect("v41 prefill_continuation end")
                    .0,
            );
            assert_eq!(
                cont_fn.matches("turn.offer(").count(),
                1,
                "v41 prefill_continuation must offer once per chunk"
            );
        }
        // Review #4813 #3: TTS sidecar synthesis must use `acquire_sidecar_turn`
        // so it inherits the `scheduler_attached` fail-closed guard.
        let tts_src = std::fs::read_to_string(crates.join("cuteafd-sidecar-tts/src/serve.rs"))?;
        assert!(
            tts_src.contains("acquire_sidecar_turn(gpu_turn)"),
            "cuteafd-sidecar-tts/src/serve.rs must acquire piece turns via acquire_sidecar_turn"
        );
        let shared_delegates = [
            ("cuteafd-family-ergo/src/families/ergo/scheduler.rs", "common::schedule("),
            ("cuteafd-family-ling3/src/families/ling3/scheduler.rs", "common::schedule("),
            ("cuteafd-family-nemochonk/src/families/nemochonk/scheduler.rs", "common::schedule("),
            ("cuteafd-family-glm54/src/families/glm54/serve.rs", "schedule(&backend,"),
            ("cuteafd-family-ling33/src/families/ling33/serve.rs", "schedule(backend,"),
            ("cuteafd-family-qwen4/src/families/qwen4/serve.rs", "scheduler::schedule("),
            ("cuteafd-family-qwen3-5/src/families/qwen3_5/serve.rs", "scheduler::schedule("),
            ("cuteafd-family-kimi-k3/src/families/kimi_k3/serve.rs", "scheduler::schedule("),
            ("cuteafd-family-step5/src/families/step5/serve.rs", "scheduler::schedule("),
            ("cuteafd-family-minimax-m3/src/families/minimax_m3/serve.rs", "scheduler::schedule("),
            ("cuteafd-family-muse-glimmer/src/families/muse_glimmer/serve.rs", "scheduler::schedule("),
            ("cuteafd-family-muse-spark/src/families/muse_spark/serve.rs", "scheduler::schedule("),
            ("cuteafd-family-ernie55-flash/src/families/ernie55_flash/executor/startup.rs", "scheduler::schedule("),
            ("cuteafd-family-inkling2/src/families/inkling2/serve.rs", "scheduler::schedule("),
            ("cuteafd-family-hy4/src/families/hy4/serve.rs", "scheduler::schedule("),
            ("cuteafd-family-hy4/src/families/hy4_flash/serve.rs", "scheduler::schedule("),
            ("cuteafd-family-lfm3/src/families/lfm3/serve.rs", "scheduler::schedule("),
        ];
        for (rel, needle) in shared_delegates {
            let src = std::fs::read_to_string(crates.join(rel))?;
            assert!(
                src.contains(needle),
                "{rel} must delegate to shared qwen::scheduler ({needle})"
            );
        }

        // ELASTIC_VMM=on admits ONLY serve-qwen4 and refuses every other family fail-closed!
        let qwen_elastic = super::cli::Cli::try_parse_from([
            "cuteafd",
            "serve-qwen4",
            "--snapshot",
            "/model",
            "--native-lib",
            "/native.so",
            "--sidecar-lfm3-snapshot",
            "/lfm3",
            "--elastic-vmm",
            "on",
            "--elastic-vmm-slab-mib",
            "16",
            "--sidecar-prefix-floor",
            "0.25",
            "--sidecar-stage-timeout-ms",
            "2000",
            "--elastic-vmm-min-dwell-ms",
            "5000",
            "--elastic-vmm-idle-evict-ms",
            "60000",
        ])?
        .command;
        let (qapi, qfam, qhost) = super::command_api_args(&qwen_elastic).unwrap();
        assert!(qapi.sidecar.elastic_vmm_enabled());
        qapi.sidecar
            .validate_cpu_for_family(qfam, qhost, "Linux version 6.14.0-generic")?;
        assert_eq!(qapi.sidecar.elastic_vmm_config().stage_timeout_ms, 2000);
        assert_eq!(qapi.sidecar.elastic_vmm_config().voice_stage_timeout_ms, 500);

        // ELASTIC_VMM=on also admits Qwen4 with ASR + TTS (alone or with LFM3) and honors explicit timeout overrides.
        let qwen_audio = super::cli::Cli::try_parse_from([
            "cuteafd",
            "serve-qwen4",
            "--snapshot",
            "/model",
            "--native-lib",
            "/native.so",
            "--sidecar-asr-snapshot",
            "/asr",
            "--sidecar-tts-snapshot",
            "/tts",
            "--elastic-vmm",
            "on",
            "--sidecar-stage-timeout-ms",
            "750",
        ])?
        .command;
        let (aapi, afam, ahost) = super::command_api_args(&qwen_audio).unwrap();
        assert!(aapi.sidecar.elastic_vmm_enabled());
        assert!(aapi.sidecar.asr_in_process_enabled());
        assert!(aapi.sidecar.tts_in_process_enabled());
        aapi.sidecar
            .validate_cpu_for_family(afam, ahost, "Linux version 6.14.0-generic")?;
        assert_eq!(aapi.sidecar.elastic_vmm_config().stage_timeout_ms, 750);
        assert_eq!(aapi.sidecar.elastic_vmm_config().voice_stage_timeout_ms, 750);

        for refused_sub in ["serve-mimo", "serve-glm", "serve-glmf", "serve-hy4f", "serve-native", "serve-dsv4", "serve-lfm3"] {
            let cmd = super::cli::Cli::try_parse_from([
                "cuteafd",
                refused_sub,
                "--snapshot",
                "/model",
                "--native-lib",
                "/native.so",
                "--elastic-vmm",
                "on",
            ])?
            .command;
            let (rapi, rfam, rhost) = super::command_api_args(&cmd).unwrap();
            let err = rapi
                .sidecar
                .validate_cpu_for_family(rfam, rhost, "Linux version 6.14.0-generic")
                .expect_err(&format!("{refused_sub} must fail closed on --elastic-vmm on"));
            assert!(
                err.to_string().contains("allowlist"),
                "{refused_sub}: expected allowlist refusal, got {err}"
            );
        }

        // ELASTIC_VMM_SLAB_MIB < 16 fails closed!
        let bad_slab = super::cli::Cli::try_parse_from([
            "cuteafd",
            "serve-qwen4",
            "--snapshot",
            "/model",
            "--native-lib",
            "/native.so",
            "--elastic-vmm",
            "on",
            "--elastic-vmm-slab-mib",
            "2",
        ])?
        .command;
        let (sapi, sfam, shost) = super::command_api_args(&bad_slab).unwrap();
        assert!(
            sapi.sidecar
                .validate_cpu_for_family(sfam, shost, "Linux version 6.14.0-generic")
                .is_err(),
            "--elastic-vmm-slab-mib 2 must fail closed"
        );
        Ok(())
    }

    #[test]
    fn coordinator_devices_preserve_nonzero_lead_and_split_order() -> anyhow::Result<()> {
        let args = ["cuteafd", "serve-step5", "--snapshot", "/model", "--native-lib", "/native.so",
            "--device", "7"];
        let single = super::commands::family::command().try_get_matches_from(args)?;
        assert_eq!(super::coordinator_devices(&single), [7]);
        let pair = super::commands::family::command()
            .try_get_matches_from(args.into_iter().chain(["--split-device", "2"]))?;
        assert_eq!(super::coordinator_devices(&pair), [7, 2]);
        Ok(())
    }

    #[test]
    fn sidecar_asr_allows_tp2_across_all_22_multi_rtx_commands_and_refuses_unsupported_topologies() -> anyhow::Result<()> {
        use clap::{FromArgMatches, Parser};
        let multi_rtx_cases: Vec<(&str, Vec<&str>)> = vec![
            ("serve-native", vec!["--rtx-gpus", "2"]),
            ("serve-dsv4", vec!["--split-device", "1"]),
            ("serve-glm", vec!["--split-device", "1"]),
            ("serve-glmf", vec!["--split-device", "1"]),
            ("serve-glm54", vec!["--split-device", "1"]),
            ("serve-ling33", vec!["--split-device", "1"]),
            ("serve-mimo", vec!["--split-device", "1"]),
            ("serve-qwen4", vec!["--split-device", "1"]),
            ("serve-qwen35", vec!["--split-device", "1"]),
            ("serve-kimi", vec!["--split-device", "1"]),
            ("serve-step5", vec!["--split-device", "1"]),
            ("serve-minimax", vec!["--split-device", "1"]),
            ("serve-muse-glimmer", vec!["--split-device", "1"]),
            ("serve-muse", vec!["--split-device", "1"]),
            ("serve-ergo", vec!["--split-device", "1"]),
            ("serve-ling3", vec!["--split-device", "1"]),
            ("serve-nemochonk", vec!["--split-device", "1"]),
            ("serve-ernie55f", vec!["--split-device", "1"]),
            ("serve-inkling2", vec!["--split-device", "1"]),
            ("serve-hy4f", vec!["--split-device", "1"]),
            ("serve-hy4", vec!["--split-device", "1"]),
            ("serve-lfm3", vec!["--split-device", "1"]),
        ];
        let no_env = |_: &str| None;
        let lazy_env = |k: &str| (k == "CUDA_MODULE_LOADING").then(|| "LAZY".to_owned());
        for (sub, tp2_flags) in multi_rtx_cases {
            let mut argv = vec![
                "cuteafd",
                sub,
                "--snapshot",
                "/model",
                "--native-lib",
                "/native.so",
                "--sidecar-asr-snapshot",
                "/asr",
            ];
            argv.extend_from_slice(&tp2_flags);
            let matches = super::commands::family::command().try_get_matches_from(argv)?;
            assert_eq!(super::coordinator_devices(&matches), [0, 1], "{sub}");
            let cli = super::Cli::from_arg_matches(&matches)?;
            let (api, family, host_placement) =
                super::command_api_args(&cli.command).expect("serve command has api args");
            assert!(api.sidecar.asr_enabled(), "{sub}");
            assert!(
                super::command_is_paired_rtx(&cli.command),
                "{sub} with {tp2_flags:?} must enable shared TP2 GpuTurn for ASR"
            );
            api.validate_sidecar_cpu_for_family(family, host_placement)?;
            super::validate_sidecar_topology(&api.sidecar, &matches)?;
            super::validate_sidecar_asr_tp2_support(&cli.command)?;
            super::validate_sidecar_paired_turn_contract(&cli.command, &matches)?;
            // TP2 ASR enforces CUDA_MODULE_LOADING=EAGER and refuses explicit LAZY.
            assert_eq!(
                super::resolve_sidecar_cuda_module_loading(&cli.command, no_env)?,
                super::SidecarCudaLoadingAction::SetEager,
                "{sub} TP2 ASR must default CUDA_MODULE_LOADING=EAGER"
            );
            assert!(
                super::resolve_sidecar_cuda_module_loading(&cli.command, lazy_env).is_err(),
                "{sub} TP2 ASR must refuse explicit CUDA_MODULE_LOADING=LAZY"
            );
        }

        // Single-card launches (including serve-native --rtx-gpus 1, serve-lfm3, and serve-inkling2-mini) succeed.
        for argv in [
            vec![
                "cuteafd", "serve-native", "--snapshot", "/model", "--native-lib", "/native.so",
                "--rtx-gpus", "1", "--sidecar-asr-snapshot", "/asr",
            ],
            vec![
                "cuteafd", "serve-glmf", "--snapshot", "/model", "--native-lib", "/native.so",
                "--sidecar-asr-snapshot", "/asr",
            ],
            vec![
                "cuteafd", "serve-lfm3", "--snapshot", "/model", "--native-lib", "/native.so",
                "--sidecar-asr-snapshot", "/asr",
            ],
            vec![
                "cuteafd", "serve-inkling2-mini", "--snapshot", "/model", "--native-lib", "/native.so",
                "--sidecar-asr-snapshot", "/asr",
            ],
            vec![
                "cuteafd", "serve-glmf", "--snapshot", "/model", "--native-lib", "/native.so",
                "--sidecar-tts-snapshot", "/tts",
            ],
            vec![
                "cuteafd", "serve-lfm3", "--snapshot", "/model", "--native-lib", "/native.so",
                "--sidecar-tts-snapshot", "/tts",
            ],
            vec![
                "cuteafd", "serve-glmf", "--snapshot", "/model", "--native-lib", "/native.so",
                "--split-device", "1", "--sidecar-lfm3-snapshot", "/lfm3",
            ],
            // Spark-hosted remote ASR (`--sidecar-asr-peer`) runs on the Spark over TCP CAFDSC03
            // without touching coordinator RTX CUDA contexts, so 2-card TP2 launches succeed!
            vec![
                "cuteafd", "serve-native", "--snapshot", "/model", "--native-lib", "/native.so",
                "--rtx-gpus", "2",
                "--sidecar-asr-peer", "10.0.0.3:9203",
                "--sidecar-asr-auth-file", "/run/cuteafd/sidecar/auth.key",
                "--sidecar-asr-plan-hash", "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
                "--sidecar-asr-spark-rank", "2",
            ],
            vec![
                "cuteafd", "serve-glmf", "--snapshot", "/model", "--native-lib", "/native.so",
                "--split-device", "1",
                "--sidecar-asr-peer", "10.0.0.1:9103",
                "--sidecar-asr-auth-file", "/run/cuteafd/sidecar/auth.key",
                "--sidecar-asr-plan-hash", "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
                "--sidecar-asr-spark-rank", "0",
            ],
        ] {
            let matches = super::commands::family::command().try_get_matches_from(argv)?;
            let cli = super::Cli::from_arg_matches(&matches)?;
            let (api, _, _) = super::command_api_args(&cli.command).expect("serve command has api args");
            super::validate_sidecar_topology(&api.sidecar, &matches)?;
            super::validate_sidecar_asr_tp2_support(&cli.command)?;
        }

        // Unsupported >2 RTX topology fails closed both at CLI parsing and in validate_sidecar_asr_tp2_support.
        assert!(
            super::cli::Cli::try_parse_from([
                "cuteafd", "serve-native", "--snapshot", "/model", "--native-lib", "/native.so",
                "--rtx-gpus", "3", "--sidecar-asr-snapshot", "/asr",
            ])
            .is_err(),
            "--rtx-gpus 3 must be rejected at CLI parse"
        );
        let mut over_two = super::cli::Cli::try_parse_from([
            "cuteafd", "serve-native", "--snapshot", "/model", "--native-lib", "/native.so",
            "--rtx-gpus", "2", "--sidecar-asr-snapshot", "/asr",
        ])?
        .command;
        if let super::Commands::ServeNative(ref mut args) = over_two {
            args.rtx_gpus = 3;
        }
        let err_gt2 = super::validate_sidecar_asr_tp2_support(&over_two)
            .expect_err("rtx_gpus > 2 with ASR sidecar must fail closed");
        assert!(
            format!("{err_gt2:#}").contains("at most 2 coordinator RTX GPUs"),
            "unexpected >2 RTX refusal: {err_gt2:#}"
        );

        // Non-primary commands reject --sidecar-asr-snapshot at CLI parse.
        for bad_non_serve in [
            vec!["cuteafd", "doctor", "--sidecar-asr-snapshot", "/asr"],
            vec!["cuteafd", "plan", "/model", "--sidecar-asr-snapshot", "/asr"],
            vec![
                "cuteafd", "gateway", "--model", "m", "--upstream-url", "http://127.0.0.1:8000",
                "--sidecar-asr-snapshot", "/asr",
            ],
            vec![
                "cuteafd", "glmf-golden", "--snapshot", "/model", "--native-lib", "/native.so",
                "--golden", "/golden", "--sidecar-asr-snapshot", "/asr",
            ],
        ] {
            assert!(
                super::cli::Cli::try_parse_from(&bad_non_serve).is_err(),
                "{bad_non_serve:?} must reject --sidecar-asr-snapshot"
            );
        }

        // Coordinator with remote Spark ASR and/or TTS only does NOT require coordinator
        // CUDA_MODULE_LOADING=EAGER, and Spark `expertd-native` workers (zero CUDA graph capture
        // sites; full startup warm-up pass) keep CUDA's default LAZY loading to avoid ~1.60 GiB
        // of eager libcublasLt/libcufft UMA bloat measured on GB10 SM121.
        let remote_cmd = super::cli::Cli::try_parse_from([
            "cuteafd", "serve-native", "--snapshot", "/model", "--native-lib", "/native.so",
            "--rtx-gpus", "2",
            "--sidecar-asr-peer", "10.0.0.3:9203",
            "--sidecar-asr-auth-file", "/run/cuteafd/sidecar/auth.key",
            "--sidecar-asr-plan-hash", "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            "--sidecar-asr-spark-rank", "2",
        ])?
        .command;
        assert_eq!(
            super::resolve_sidecar_cuda_module_loading(&remote_cmd, |_| Some("LAZY".into()))?,
            super::SidecarCudaLoadingAction::NotApplicable
        );

        let remote_tts_cmd = super::cli::Cli::try_parse_from([
            "cuteafd", "serve-native", "--snapshot", "/model", "--native-lib", "/native.so",
            "--rtx-gpus", "2",
            "--sidecar-tts-peer", "10.0.0.4:9203",
            "--sidecar-tts-auth-file", "/run/cuteafd/sidecar/auth.key",
            "--sidecar-tts-plan-hash", "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            "--sidecar-tts-spark-rank", "3",
        ])?
        .command;
        assert_eq!(
            super::resolve_sidecar_cuda_module_loading(&remote_tts_cmd, |_| Some("LAZY".into()))?,
            super::SidecarCudaLoadingAction::NotApplicable
        );
        super::validate_sidecar_tts_tp2_support(&remote_tts_cmd)?;

        let remote_both_cmd = super::cli::Cli::try_parse_from([
            "cuteafd", "serve-dsv4", "--snapshot", "/model", "--native-lib", "/native.so",
            "--split-device", "1",
            "--sidecar-asr-peer", "10.0.0.4:9103",
            "--sidecar-asr-auth-file", "/run/cuteafd/sidecar/auth.key",
            "--sidecar-asr-plan-hash", "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            "--sidecar-asr-spark-rank", "3",
            "--sidecar-tts-peer", "10.0.0.4:9103",
            "--sidecar-tts-auth-file", "/run/cuteafd/sidecar/auth.key",
            "--sidecar-tts-plan-hash", "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            "--sidecar-tts-spark-rank", "3",
        ])?
        .command;
        assert_eq!(
            super::resolve_sidecar_cuda_module_loading(&remote_both_cmd, |_| Some("LAZY".into()))?,
            super::SidecarCudaLoadingAction::NotApplicable
        );
        super::validate_sidecar_tts_tp2_support(&remote_both_cmd)?;

        for spark_worker_argv in [
            vec![
                "cuteafd", "expertd-native", "--native-lib", "/native.so",
                "--rank", "0",
                "--device-budget-bytes", "128849018880",
                "--sidecar-only",
                "--sidecar-listen", "127.0.0.1:9203",
                "--sidecar-auth-file", "/run/cuteafd/sidecar/auth.key",
                "--sidecar-plan-hash", "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
                "--sidecar-asr-snapshot", "/asr",
            ],
            vec![
                "cuteafd", "expertd-native", "--native-lib", "/native.so",
                "--rank", "0",
                "--device-budget-bytes", "128849018880",
                "--sidecar-only",
                "--sidecar-listen", "127.0.0.1:9203",
                "--sidecar-auth-file", "/run/cuteafd/sidecar/auth.key",
                "--sidecar-plan-hash", "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
                "--sidecar-tts-snapshot", "/tts",
            ],
            vec![
                "cuteafd", "expertd-native", "--native-lib", "/native.so",
                "--rank", "0",
                "--device-budget-bytes", "128849018880",
                "--sidecar-only",
                "--sidecar-listen", "127.0.0.1:9203",
                "--sidecar-auth-file", "/run/cuteafd/sidecar/auth.key",
                "--sidecar-plan-hash", "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
                "--sidecar-asr-snapshot", "/asr",
                "--sidecar-tts-snapshot", "/tts",
            ],
        ] {
            let spark_worker_cmd = super::cli::Cli::try_parse_from(&spark_worker_argv)?.command;
            assert_eq!(
                super::resolve_sidecar_cuda_module_loading(&spark_worker_cmd, |_| None)?,
                super::SidecarCudaLoadingAction::NotApplicable
            );
            assert_eq!(
                super::resolve_sidecar_cuda_module_loading(&spark_worker_cmd, |_| Some("LAZY".into()))?,
                super::SidecarCudaLoadingAction::NotApplicable
            );
        }

        // TTS sidecar flags parse cleanly, coexist with LFM3, and are even allowed on serve-lfm3.
        let both_cmd = super::cli::Cli::try_parse_from([
            "cuteafd",
            "serve-glmf",
            "--snapshot",
            "/model",
            "--native-lib",
            "/native.so",
            "--sidecar-lfm3-snapshot",
            "/lfm3",
            "--sidecar-tts-snapshot",
            "/tts",
            "--sidecar-tts-default-voice",
            "eric",
            "--sidecar-tts-alias",
            "gpt-4o-mini-tts",
        ])?
        .command;
        let (api_both, family_both, host_both) = super::command_api_args(&both_cmd).unwrap();
        assert!(api_both.sidecar.lfm3_enabled());
        assert!(api_both.sidecar.tts_enabled());
        api_both.validate_sidecar_cpu_for_family(family_both, host_both)?;

        let tts_on_lfm3 = super::cli::Cli::try_parse_from([
            "cuteafd",
            "serve-lfm3",
            "--snapshot",
            "/lfm3",
            "--native-lib",
            "/native.so",
            "--sidecar-tts-snapshot",
            "/tts",
        ])?
        .command;
        let (api_tol, family_tol, host_tol) = super::command_api_args(&tts_on_lfm3).unwrap();
        assert_eq!(family_tol, "lfm3");
        api_tol.validate_sidecar_cpu_for_family(family_tol, host_tol)?;

        let bad_voice = super::cli::Cli::try_parse_from([
            "cuteafd",
            "serve-glmf",
            "--snapshot",
            "/model",
            "--native-lib",
            "/native.so",
            "--sidecar-tts-snapshot",
            "/tts",
            "--sidecar-tts-default-voice",
            "nonexistent",
        ])?
        .command;
        let (api_bad, family_bad, host_bad) = super::command_api_args(&bad_voice).unwrap();
        assert!(api_bad.validate_sidecar_cpu_for_family(family_bad, host_bad).is_err());
        Ok(())
    }

    #[test]
    fn sidecar_tts_cuda_module_loading_defaults_eager_and_refuses_lazy() -> anyhow::Result<()> {
        let exe = std::env::current_exe()?;
        for (case, env_snap) in [("no_env", None), ("with_env", Some("/tts"))] {
            let mut cmd = std::process::Command::new(&exe);
            cmd.args([
                "--exact",
                "media_defaults_tests::sidecar_tts_cuda_module_loading_env_child",
                "--ignored",
                "--nocapture",
            ])
            .env("CUTEAFD_TTS_LOADING_TEST_CASE", case);
            match env_snap {
                Some(path) => {
                    cmd.env("CUTEAFD_SIDECAR_TTS_SNAPSHOT", path);
                }
                None => {
                    cmd.env_remove("CUTEAFD_SIDECAR_TTS_SNAPSHOT");
                }
            }
            let out = cmd.output()?;
            let stdout = String::from_utf8_lossy(&out.stdout);
            let marker = format!("TTS_LOADING_CHILD_OK:{case}");
            anyhow::ensure!(
                out.status.success() && stdout.contains(&marker) && stdout.contains("1 passed"),
                "child case {case} failed or did not execute helper (status={:?}):\nstdout:\n{}\nstderr:\n{}",
                out.status,
                stdout,
                String::from_utf8_lossy(&out.stderr)
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "subprocess helper invoked by sidecar_tts_cuda_module_loading_defaults_eager_and_refuses_lazy"]
    fn sidecar_tts_cuda_module_loading_env_child() -> anyhow::Result<()> {
        use clap::Parser;
        use std::ffi::OsStr;

        let parse_cmd = |argv: &[&str]| -> anyhow::Result<super::cli::Commands> {
            Ok(super::cli::Cli::try_parse_from(argv)?.command)
        };
        let case = std::env::var("CUTEAFD_TTS_LOADING_TEST_CASE")
            .unwrap_or_else(|_| "no_env".to_owned());

        match case.as_str() {
            "no_env" => {
                let cmd_tts = parse_cmd(&[
                    "cuteafd",
                    "serve-glmf",
                    "--snapshot",
                    "/model",
                    "--native-lib",
                    "/native.so",
                    "--sidecar-tts-snapshot",
                    "/tts",
                ])?;
                let mut set_to = None;
                super::configure_sidecar_tts_cuda_module_loading(&cmd_tts, None, |k, v| {
                    set_to = Some((k.to_owned(), v.to_owned()))
                })?;
                assert_eq!(set_to, Some(("CUDA_MODULE_LOADING".into(), "EAGER".into())));

                let mut set_empty = None;
                super::configure_sidecar_tts_cuda_module_loading(
                    &cmd_tts,
                    Some(OsStr::new("")),
                    |k, v| set_empty = Some((k.to_owned(), v.to_owned())),
                )?;
                assert_eq!(set_empty, Some(("CUDA_MODULE_LOADING".into(), "EAGER".into())));

                let mut called = false;
                super::configure_sidecar_tts_cuda_module_loading(
                    &cmd_tts,
                    Some(OsStr::new("EAGER")),
                    |_, _| called = true,
                )?;
                assert!(!called);

                for loading in ["LAZY", "lazy", "bogus"] {
                    let err = super::configure_sidecar_tts_cuda_module_loading(
                        &cmd_tts,
                        Some(OsStr::new(loading)),
                        |_, _| panic!("must not mutate env on refusal"),
                    )
                    .unwrap_err();
                    assert!(
                        format!("{err:#}").contains("CUDA_MODULE_LOADING=EAGER"),
                        "unexpected error: {err:#}"
                    );
                }

                // Without CLI flag or env var, serve-glmf leaves LAZY untouched.
                let cmd_plain = parse_cmd(&[
                    "cuteafd",
                    "serve-glmf",
                    "--snapshot",
                    "/model",
                    "--native-lib",
                    "/native.so",
                ])?;
                super::configure_sidecar_tts_cuda_module_loading(
                    &cmd_plain,
                    Some(OsStr::new("LAZY")),
                    |_, _| panic!("must not mutate env when TTS is inactive"),
                )?;
            }
            "with_env" => {
                // Inherited CUTEAFD_SIDECAR_TTS_SNAPSHOT activates TTS on serve-glmf (sets EAGER / refuses LAZY).
                let cmd_env_serve = parse_cmd(&[
                    "cuteafd",
                    "serve-glmf",
                    "--snapshot",
                    "/model",
                    "--native-lib",
                    "/native.so",
                ])?;
                let mut set_env_to = None;
                super::configure_sidecar_tts_cuda_module_loading(&cmd_env_serve, None, |k, v| {
                    set_env_to = Some((k.to_owned(), v.to_owned()))
                })?;
                assert_eq!(set_env_to, Some(("CUDA_MODULE_LOADING".into(), "EAGER".into())));
                assert!(super::configure_sidecar_tts_cuda_module_loading(
                    &cmd_env_serve,
                    Some(OsStr::new("LAZY")),
                    |_, _| panic!("must not mutate env on refusal"),
                )
                .is_err());

                // Excluded non-serving commands ignore inherited CUTEAFD_SIDECAR_TTS_SNAPSHOT even with LAZY.
                for argv in [
                    vec!["cuteafd", "doctor"],
                    vec![
                        "cuteafd",
                        "gateway",
                        "--model",
                        "test",
                        "--upstream-url",
                        "http://127.0.0.1:8080",
                    ],
                ] {
                    let cmd = parse_cmd(&argv)?;
                    super::configure_sidecar_tts_cuda_module_loading(
                        &cmd,
                        Some(OsStr::new("LAZY")),
                        |_, _| panic!("must not mutate env on excluded command {argv:?}"),
                    )?;
                }
            }
            other => anyhow::bail!("unexpected test case {other}"),
        }
        println!("TTS_LOADING_CHILD_OK:{case}");
        Ok(())
    }

    #[test]
    fn sidecar_tts_tp2_gate_refuses_unwired_deepseek_and_allows_wired_families() -> anyhow::Result<()> {
        use clap::Parser;
        // 2-card DeepSeek V4.1 and DeepSeek V4 fail closed until their custom schedulers wire GpuTurn.
        for argv in [
            vec![
                "cuteafd",
                "serve-native",
                "--snapshot",
                "/model",
                "--native-lib",
                "/native.so",
                "--rtx-gpus",
                "2",
                "--sidecar-tts-snapshot",
                "/tts",
            ],
            vec![
                "cuteafd",
                "serve-dsv4",
                "--snapshot",
                "/model",
                "--native-lib",
                "/native.so",
                "--split-device",
                "1",
                "--sidecar-tts-snapshot",
                "/tts",
            ],
        ] {
            let cmd = super::cli::Cli::try_parse_from(&argv)?.command;
            let err = super::validate_sidecar_tts_tp2_support(&cmd)
                .expect_err(&format!("expected TP2 TTS refusal for {argv:?}"));
            assert!(
                format!("{err:#}").contains("GpuTurn"),
                "unexpected error for {argv:?}: {err:#}"
            );
        }

        // Single-card DeepSeek V4.1 / V4 and 2-card wired families (including serve-lfm3) pass.
        for argv in [
            vec![
                "cuteafd",
                "serve-native",
                "--snapshot",
                "/model",
                "--native-lib",
                "/native.so",
                "--rtx-gpus",
                "1",
                "--sidecar-tts-snapshot",
                "/tts",
            ],
            vec![
                "cuteafd",
                "serve-dsv4",
                "--snapshot",
                "/model",
                "--native-lib",
                "/native.so",
                "--sidecar-tts-snapshot",
                "/tts",
            ],
            vec![
                "cuteafd",
                "serve-lfm3",
                "--snapshot",
                "/lfm3",
                "--native-lib",
                "/native.so",
                "--split-device",
                "1",
                "--sidecar-tts-snapshot",
                "/tts",
            ],
            vec![
                "cuteafd",
                "serve-glmf",
                "--snapshot",
                "/model",
                "--native-lib",
                "/native.so",
                "--split-device",
                "1",
                "--sidecar-tts-snapshot",
                "/tts",
            ],
            vec![
                "cuteafd",
                "serve-native",
                "--snapshot",
                "/model",
                "--native-lib",
                "/native.so",
                "--rtx-gpus",
                "2",
            ],
        ] {
            let cmd = super::cli::Cli::try_parse_from(&argv)?.command;
            super::validate_sidecar_tts_tp2_support(&cmd)?;
        }
        Ok(())
    }

    #[test]
    fn merge_remote_spark_sidecar_owners_combines_cohosted_and_preserves_separate_ranks() -> anyhow::Result<()> {
        use cuteafd_transport::sidecar_rpc::{SidecarLedgerReport, SidecarProbeResponse};
        use cuteafd_transport::worker_selection::{PreweightMemorySample, PreweightSamplePhase};
        use crate::shared::placement::preweight::SidecarPreweightOwner;

        let make_probe = |rank: usize, media_reserved_bytes: u64, ledgers: Vec<SidecarLedgerReport>| {
            SidecarProbeResponse {
                plan_hash: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".into(),
                rank,
                world: 1,
                sidecar_only: true,
                preweight: PreweightMemorySample {
                    rank,
                    world: 1,
                    session_id: 7,
                    device_id: 0,
                    device_name: "NVIDIA GB10".into(),
                    arch: "sm_121".into(),
                    sm_major: 12,
                    sm_minor: 1,
                    phase: PreweightSamplePhase::PostMediaPreweight,
                    physical_bytes: 120 << 30,
                    free_bytes: 110 << 30,
                    pre_media_free_bytes: Some(117 << 30),
                    media_reserved_bytes,
                    source: "cuda_allocatable_memory_info".into(),
                },
                sidecar_ledgers: ledgers,
                process_rss_bytes: 0,
                models: vec![],
                cancel_metrics: Default::default(),
                tts_cancel_metrics: None,
            }
        };
        let asr_ledger = SidecarLedgerReport {
            sidecar: "qwen3-asr".into(),
            device: 0,
            weights_bytes: 1_500_000_000,
            kv_bytes: 200_000_000,
            workspace_bytes: 100_000_000,
            graphs_bytes: 0,
            other_bytes: 0,
            pool_tokens: 8192,
            served_context: 8192,
            rpc_buffer_cap_bytes: 57_600_000,
        };
        let tts_ledger = SidecarLedgerReport {
            sidecar: "qwen3-tts".into(),
            device: 0,
            weights_bytes: 2_268_872_960,
            kv_bytes: 474_284_032,
            workspace_bytes: 102_811_648,
            graphs_bytes: 0,
            other_bytes: 0,
            pool_tokens: 4096,
            served_context: 4096,
            rpc_buffer_cap_bytes: cuteafd_loader_plan::plan::sidecar::TTS_RPC_BUFFER_BYTES,
        };
        let combined_native = asr_ledger.total_bytes() + tts_ledger.total_bytes();
        let cohosted_probe = make_probe(0, combined_native, vec![asr_ledger.clone(), tts_ledger.clone()]);
        let asr_owner = SidecarPreweightOwner {
            rank: 0,
            planned_total_bytes: asr_ledger.total_bytes() + 300_000_000,
            planned_native_ledger_bytes: asr_ledger.total_bytes(),
            planned_blas_bytes: 67_508_224,
            sidecar_names: vec!["qwen3-asr".into()],
        };
        let tts_owner = SidecarPreweightOwner {
            rank: 0,
            planned_total_bytes: tts_ledger.total_bytes() + 500_000_000,
            planned_native_ledger_bytes: tts_ledger.total_bytes(),
            planned_blas_bytes: 226_183_168,
            sidecar_names: vec!["qwen3-tts".into()],
        };
        let merged = super::merge_remote_spark_sidecar_owners(&[
            (&cohosted_probe, &asr_owner, true),
            (&cohosted_probe, &tts_owner, true),
        ])?;
        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].1.rank, 0);
        assert_eq!(merged[0].1.planned_native_ledger_bytes, combined_native);
        assert_eq!(
            merged[0].1.planned_total_bytes,
            asr_owner.planned_total_bytes + tts_owner.planned_total_bytes
        );
        assert_eq!(
            merged[0].1.planned_blas_bytes,
            asr_owner.planned_blas_bytes + tts_owner.planned_blas_bytes
        );
        assert_eq!(merged[0].1.sidecar_names, vec!["qwen3-asr", "qwen3-tts"]);

        // Separate Sparks remain distinct entries ordered by rank.
        let p0 = make_probe(0, asr_ledger.total_bytes(), vec![asr_ledger]);
        let p1 = make_probe(1, tts_ledger.total_bytes(), vec![tts_ledger]);
        let mut tts_r1 = tts_owner;
        tts_r1.rank = 1;
        let separate = super::merge_remote_spark_sidecar_owners(&[
            (&p1, &tts_r1, true),
            (&p0, &asr_owner, true),
        ])?;
        assert_eq!(separate.len(), 2);
        assert_eq!(separate[0].1.rank, 0);
        assert_eq!(separate[1].1.rank, 1);
        Ok(())
    }
}

fn configure_sidecar_tts_cuda_module_loading(
    command: &Commands,
    current_loading: Option<&std::ffi::OsStr>,
    set_env: impl FnOnce(&str, &str),
) -> Result<Option<&'static str>> {
    let action = resolve_sidecar_cuda_module_loading(command, |_| {
        current_loading.map(|v| v.to_string_lossy().into_owned())
    })?;
    match action {
        SidecarCudaLoadingAction::NotApplicable => Ok(None),
        SidecarCudaLoadingAction::AlreadyEager => {
            Ok(Some("CUDA_MODULE_LOADING=EAGER (configured for in-process sidecar)"))
        }
        SidecarCudaLoadingAction::SetEager => {
            set_env("CUDA_MODULE_LOADING", "EAGER");
            Ok(Some(
                "CUDA_MODULE_LOADING=EAGER (auto-enabled for in-process sidecar; ~212 MiB eager module overhead on RTX)",
            ))
        }
    }
}

struct ParsedStartup {
    command: Commands,
    matches: clap::ArgMatches,
    selected_view: Option<cuteafd_loader_placement::plan::checkpoint::CheckpointView>,
    initial_budget: cli::MemoryArgs,
    initial_vision: Option<cuteafd_loader_plan::plan::MediaMode>,
    initial_audio: Option<cuteafd_loader_plan::plan::MediaMode>,
    initial_image_cap: Option<u32>,
    initial_fetch: Option<cuteafd_api::openai::media::ImageUrlFetch>,
    initial_reply: cuteafd_core::spark_reply::SparkReplyFormats,
    initial_weight_budget: Option<f64>,
    initial_graph_floor: Option<String>,
    initial_graph_policy: (bool, bool, u64),
    initial_transform: Option<cuteafd_core::spark_reply::SparkReplyTransform>,
    family_budget: cli::MemoryArgs,
    family_vision: Option<cuteafd_loader_plan::plan::MediaMode>,
    family_audio: Option<cuteafd_loader_plan::plan::MediaMode>,
    family_image_cap: Option<u32>,
    family_fetch: Option<cuteafd_api::openai::media::ImageUrlFetch>,
    wait_policy: cuteafd_transport::wait_policy::WaitPolicy,
    family_reply: cuteafd_core::spark_reply::SparkReplyFormats,
    family_weight_budget: Option<f64>,
    family_graph_floor: Option<String>,
    family_graph_policy: (bool, bool, u64),
}

fn parse_startup_cli(initial: clap::ArgMatches) -> Result<Option<ParsedStartup>> {
    let parse = |matches: clap::ArgMatches| match Cli::from_arg_matches(&matches) {
        Ok(mut cli) => {
            if let Some(samples) = &cli.spark_memory_samples {
                if let Err(error) =
                    cuteafd_loader_placement::serving_capacity::spark_memory::install_samples(
                        samples,
                    )
                {
                    clap::Error::raw(
                        clap::error::ErrorKind::ValueValidation,
                        format!("invalid --spark-memory-samples: {error}"),
                    )
                    .exit();
                }
            }
            if let Err(error) = cli::resolve_tp2_dflash(&mut cli.command, &matches) {
                clap::Error::raw(clap::error::ErrorKind::ValueValidation, error.to_string()).exit();
            }
            if let Err(error) = commands::family::refuse_unresolved_decode_graph_buckets(&matches, &cli.command) {
                clap::Error::raw(clap::error::ErrorKind::ValueValidation, error.to_string()).exit();
            }
            if let Some(Err(error)) = cli
                .ergo_expert_activations
                .map(cuteafd_ffi::ergo::set_expert_activations)
            {
                clap::Error::raw(clap::error::ErrorKind::ValueValidation, format!("{error:#}"))
                    .exit();
            }
            if let Some(Err(error)) = cli
                .ergo_spark_exl3
                .map(cuteafd_core::set_ergo_spark_exl3_mode)
            {
                clap::Error::raw(clap::error::ErrorKind::ValueValidation, error).exit();
            }
            if let Some(Err(error)) = cli
                .ergo_expert_input
                .map(cuteafd_core::set_ergo_expert_input)
            {
                clap::Error::raw(clap::error::ErrorKind::ValueValidation, error).exit();
            }
            if let Commands::Plan(args) = &mut cli.command {
                args.spark_memory_samples = cli.spark_memory_samples.clone();
                if let Some((_, options)) = matches.subcommand() {
                    args.explicit_settings = cli::explicit_settings(options);
                }
                if cli.audio.is_some() {
                    args.explicit_settings.insert("audio".into());
                }
            }
            (
                cli.command,
                matches,
                cli.memory,
                cli.vision,
                cli.audio,
                cli.max_image_tokens,
                cli.image_url_fetch,
                cuteafd_transport::wait_policy::WaitPolicy {
                    wait: cli.host_wait,
                    idle_park: std::time::Duration::from_secs_f64(cli.idle_park_seconds),
                },
                cuteafd_core::spark_reply::SparkReplyFormats {
                    prefill: cli.spark_prefill_reply_format,
                    decode: cli.spark_decode_reply_format,
                },
                cli.coordinator_weight_budget_gib,
                cli.graph_disable_low_mem,
                (
                    cli.graph_no_prewarm,
                    cli.graph_donor_always,
                    cli.graph_donor_cold_lag,
                ),
            )
        }
        Err(error) => error.exit(),
    };
    let (
        command,
        matches,
        initial_budget,
        initial_vision,
        initial_audio,
        initial_image_cap,
        initial_fetch,
        initial_wait,
        initial_reply,
        initial_weight_budget,
        initial_graph_floor,
        initial_graph_policy,
    ) = parse(initial);
    let initial_transform = matches
        .try_get_one::<cuteafd_core::spark_reply::SparkReplyTransform>("spark_reply_transform")
        .ok()
        .flatten()
        .copied();
    let mut selected_view = None;
    // `serve` and `golden` pick the family and stand for its own command.
    let (
        command,
        matches,
        family_budget,
        family_vision,
        family_audio,
        family_image_cap,
        family_fetch,
        wait_policy,
        family_reply,
        family_weight_budget,
        family_graph_floor,
        family_graph_policy,
    ) = match command {
        Commands::Serve(args) => {
            match commands::family::resolve(commands::family::Kind::Serve, args)? {
                Some(resolved) => {
                    selected_view = resolved.view;
                    parse(commands::family::command().get_matches_from(resolved.argv))
                }
                None => return Ok(None),
            }
        }
        Commands::Golden(args) => {
            match commands::family::resolve(commands::family::Kind::Golden, args)? {
                Some(resolved) => {
                    selected_view = resolved.view;
                    parse(commands::family::command().get_matches_from(resolved.argv))
                }
                None => return Ok(None),
            }
        }
        command => (
            command,
            matches,
            initial_budget.clone(),
            initial_vision,
            initial_audio,
            initial_image_cap,
            initial_fetch,
            initial_wait,
            initial_reply,
            initial_weight_budget,
            initial_graph_floor.clone(),
            initial_graph_policy,
        ),
    };
    Ok(Some(ParsedStartup {
        command,
        matches,
        selected_view,
        initial_budget,
        initial_vision,
        initial_audio,
        initial_image_cap,
        initial_fetch,
        initial_reply,
        initial_weight_budget,
        initial_graph_floor,
        initial_graph_policy,
        initial_transform,
        family_budget,
        family_vision,
        family_audio,
        family_image_cap,
        family_fetch,
        wait_policy,
        family_reply,
        family_weight_budget,
        family_graph_floor,
        family_graph_policy,
    }))
}

/// Merge connected remote Spark sidecars per physical Spark rank so co-hosted
/// ASR + TTS on a single Spark reconcile together as one combined
/// `SidecarPreweightOwner` and distinct Sparks produce sorted per-rank entries.
fn merge_remote_spark_sidecar_owners(
    connected: &[(
        &cuteafd_transport::sidecar_rpc::SidecarProbeResponse,
        &shared::placement::preweight::SidecarPreweightOwner,
        bool,
    )],
) -> Result<
    Vec<(
        cuteafd_transport::sidecar_rpc::SidecarProbeResponse,
        shared::placement::preweight::SidecarPreweightOwner,
        bool,
    )>,
> {
    use std::collections::BTreeMap;
    let mut by_rank: BTreeMap<
        usize,
        (
            cuteafd_transport::sidecar_rpc::SidecarProbeResponse,
            shared::placement::preweight::SidecarPreweightOwner,
            bool,
        ),
    > = BTreeMap::new();
    for &(probe, owner, dedicated) in connected {
        owner.validate()?;
        for ledger in &probe.sidecar_ledgers {
            anyhow::ensure!(
                ledger.other_bytes == 0,
                "spark{} sidecar {} carries forbidden nonzero other_bytes ({})",
                owner.rank,
                ledger.sidecar,
                ledger.other_bytes
            );
        }
        match by_rank.get_mut(&owner.rank) {
            None => {
                by_rank.insert(owner.rank, (probe.clone(), owner.clone(), dedicated));
            }
            Some((existing_probe, existing_owner, existing_dedicated)) => {
                anyhow::ensure!(
                    *existing_dedicated == dedicated
                        && existing_probe.sidecar_only == probe.sidecar_only
                        && existing_probe.world == probe.world
                        && existing_probe.plan_hash == probe.plan_hash,
                    "co-hosted Spark sidecars on spark{} disagree on worker identity (dedicated={}/{}, sidecar_only={}/{}, world={}/{})",
                    owner.rank,
                    *existing_dedicated,
                    dedicated,
                    existing_probe.sidecar_only,
                    probe.sidecar_only,
                    existing_probe.world,
                    probe.world
                );
                anyhow::ensure!(
                    existing_probe.preweight.media_reserved_bytes
                        == probe.preweight.media_reserved_bytes,
                    "co-hosted Spark sidecars on spark{} disagree on media_reserved_bytes ({} vs {})",
                    owner.rank,
                    existing_probe.preweight.media_reserved_bytes,
                    probe.preweight.media_reserved_bytes
                );
                existing_owner.planned_total_bytes = existing_owner
                    .planned_total_bytes
                    .checked_add(owner.planned_total_bytes)
                    .with_context(|| format!("spark{} merged planned_total_bytes overflow", owner.rank))?;
                existing_owner.planned_native_ledger_bytes = existing_owner
                    .planned_native_ledger_bytes
                    .checked_add(owner.planned_native_ledger_bytes)
                    .with_context(|| {
                        format!("spark{} merged planned_native_ledger_bytes overflow", owner.rank)
                    })?;
                existing_owner.planned_blas_bytes = existing_owner
                    .planned_blas_bytes
                    .checked_add(owner.planned_blas_bytes)
                    .with_context(|| format!("spark{} merged planned_blas_bytes overflow", owner.rank))?;
                for name in &owner.sidecar_names {
                    if !existing_owner.sidecar_names.iter().any(|n| n == name) {
                        existing_owner.sidecar_names.push(name.clone());
                    }
                }
                existing_owner.validate()?;
            }
        }
    }
    Ok(by_rank.into_values().collect())
}

/// Reconcile dedicated `--sidecar-only` Interval 1 samples and install process-wide
/// per-rank Spark sidecar deductions and pre-weight owners ONCE across all connected
/// remote Spark sidecars (ASR-only, TTS-only, separate Sparks, or co-hosted on one Spark).
fn finalize_remote_spark_sidecars(
    connected: &[(
        &cuteafd_transport::sidecar_rpc::SidecarProbeResponse,
        &shared::placement::preweight::SidecarPreweightOwner,
        bool,
    )],
) -> Result<()> {
    if connected.is_empty() {
        return Ok(());
    }
    let merged = merge_remote_spark_sidecar_owners(connected)?;
    let max_rank = merged
        .iter()
        .map(|(_, owner, _)| owner.rank)
        .max()
        .unwrap_or(0);
    let mut deductions = vec![0u64; max_rank + 1];
    let mut owners = Vec::with_capacity(merged.len());
    let policy = cuteafd_core::memory_policy::MemoryPolicy::current();
    for (probe, owner, dedicated) in merged {
        if dedicated {
            shared::placement::preweight::reconcile_sidecar_only_sample(
                &probe.preweight,
                probe.world,
                &owner,
                0,
                policy.spark_cap,
                policy.spark_reserve.unwrap_or(0),
                shared::memory_report::reconcile::DEFAULT_SPARK_QUALIFICATION_BOUND_BYTES,
            )
            .with_context(|| {
                format!(
                    "reconciling --sidecar-only Interval 1 for spark{} ({:?})",
                    owner.rank, owner.sidecar_names
                )
            })?;
        }
        deductions[owner.rank] = owner.planned_total_bytes;
        owners.push(owner);
    }
    cuteafd_loader_placement::serving_capacity::spark_memory::install_sidecar_deductions(
        &deductions,
    )?;
    shared::placement::preweight::install_sidecar_preweight_owners(&owners)?;
    Ok(())
}

/// Fail closed when in-process `--sidecar-tts-snapshot` is requested on a 2-card
/// paired-RTX primary whose custom scheduler does not yet coordinate via `GpuTurn`.
/// Remote Spark-hosted TTS (`--sidecar-tts-peer`) does not touch coordinator RTX
/// contexts and works cleanly on 1-card and 2-card primaries alike.
fn validate_sidecar_tts_tp2_support(command: &Commands) -> Result<()> {
    let Some((api, _, _)) = command_api_args(command) else {
        return Ok(());
    };
    if !api.sidecar.tts_in_process_enabled() {
        return Ok(());
    }
    match command {
        Commands::ServeNative(args) if args.rtx_gpus > 1 => {
            anyhow::bail!(
                "--sidecar-tts-snapshot is not yet supported on 2-card DeepSeek V4.1 (serve-native --rtx-gpus {}); its TP2 scheduler does not yet coordinate via GpuTurn (use --rtx-gpus 1 or wait for shared TP2 GpuTurn wiring)",
                args.rtx_gpus
            );
        }
        Commands::ServeDsv4(args) if args.engine.split_device.is_some() => {
            anyhow::bail!(
                "--sidecar-tts-snapshot is not yet supported on 2-card DeepSeek V4 (serve-dsv4 --split-device); its TP2 scheduler does not yet coordinate via GpuTurn (use single-card mode or wait for shared TP2 GpuTurn wiring)"
            );
        }
        _ => Ok(()),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SidecarCudaLoadingAction {
    NotApplicable,
    AlreadyEager,
    SetEager,
}

fn resolve_sidecar_cuda_module_loading(
    command: &Commands,
    env_lookup: impl Fn(&str) -> Option<String>,
) -> Result<SidecarCudaLoadingAction> {
    // Only coordinator in-process RTX sidecars require CUDA_MODULE_LOADING=EAGER (to avoid
    // lazy module loads colliding with primary LLM CUDA graph capture on the shared RTX context).
    // Remote Spark ASR/TTS (`--sidecar-{asr,tts}-peer`) do not run on the coordinator GPU, and
    // Spark `expertd-native` workers have zero CUDA graph capture sites, run a full startup warm-up
    // pass, and stay on CUDA's default LAZY loading (avoiding ~1.60 GiB of eager fatbin UMA bloat).
    let enabled = matches!(
        command_api_args(command),
        Some((api, family, _))
            if (family != "lfm3" && api.sidecar.lfm3_enabled())
                || api.sidecar.asr_in_process_enabled()
                || api.sidecar.tts_in_process_enabled()
                || (family == "qwen4" && api.sidecar.elastic_vmm_enabled())
    );
    if !enabled {
        return Ok(SidecarCudaLoadingAction::NotApplicable);
    }
    match env_lookup("CUDA_MODULE_LOADING") {
        None => Ok(SidecarCudaLoadingAction::SetEager),
        Some(raw) if raw.trim().is_empty() => Ok(SidecarCudaLoadingAction::SetEager),
        Some(raw) if raw.trim().eq_ignore_ascii_case("EAGER") => {
            Ok(SidecarCudaLoadingAction::AlreadyEager)
        }
        Some(raw) => anyhow::bail!(
            "CUDA_MODULE_LOADING={} cannot be combined with an in-process sidecar \
             (lazy CUDA module loading on a shared context can deadlock a live primary decode \
             behind a stream wait); unset CUDA_MODULE_LOADING or set CUDA_MODULE_LOADING=EAGER",
            raw.trim()
        ),
    }
}

/// Enforce `CUDA_MODULE_LOADING=EAGER` in-process before Tokio spawns worker
/// threads and before any CUDA call whenever a serving command enables an
/// in-process sidecar (`command_api_args(&command)`), leaving non-serving
/// commands (`doctor`, `gateway`, `plan`, etc.) untouched.
fn configure_sidecar_cuda_module_loading(command: &Commands) -> Result<Option<&'static str>> {
    // Executed synchronously in main() after CLI parsing, before Tokio
    // or any worker thread is spawned and before any CUDA library loads.
    configure_sidecar_tts_cuda_module_loading(
        command,
        std::env::var_os("CUDA_MODULE_LOADING").as_deref(),
        |key, value| std::env::set_var(key, value),
    )
}

/// CUDA ordinals in primary planner rank order. Count-based launches use
/// contiguous ordinals, while explicit device pairs can be reversed.
fn coordinator_devices(matches: &clap::ArgMatches) -> Vec<i32> {
    let Some((_, sub)) = matches.subcommand() else {
        return vec![0];
    };
    if let Ok(Some(&count)) = sub.try_get_one::<u32>("rtx_gpus") {
        return (0..count as i32).collect();
    }
    let device = |key: &str| sub.try_get_one::<i32>(key).ok().flatten().copied();
    std::iter::once(device("device").unwrap_or(0)).chain(device("split_device")).collect()
}

fn command_is_multi_rtx(matches: &clap::ArgMatches) -> bool {
    coordinator_devices(matches).len() > 1
}

fn validate_sidecar_topology(
    sidecar: &shared::api::SidecarArgs,
    matches: &clap::ArgMatches,
) -> Result<()> {
    if sidecar.elastic_vmm_enabled() && command_is_multi_rtx(matches) {
        anyhow::bail!(
            "--elastic-vmm on requires a single discrete RTX PRO 6000 GPU; 2-card TP2 launches (PageOwners::Parity) are refused"
        );
    }
    Ok(())
}

/// Fail closed if any parsed serving CLI invocation enables multi-RTX flags
/// (`--split-device` or `--rtx-gpus > 1`) with an active in-process sidecar while
/// `command_is_paired_rtx` returned `false` (protects against a new family entry
/// accidentally defaulting `command_is_paired_rtx` to `false`).
fn validate_sidecar_paired_turn_contract(
    command: &Commands,
    matches: &clap::ArgMatches,
) -> Result<()> {
    let Some((api, _, _)) = command_api_args(command) else {
        return Ok(());
    };
    if !api.sidecar.in_process_enabled() {
        return Ok(());
    }
    let cli_multi_rtx = command_is_multi_rtx(matches);
    anyhow::ensure!(
        !cli_multi_rtx || command_is_paired_rtx(command),
        "multi-RTX serving command does not enable shared TP2 GpuTurn in command_is_paired_rtx; \
         refusing unprotected in-process sidecar"
    );
    Ok(())
}

/// Validate topology support when `--sidecar-asr-snapshot` is enabled.
///
/// Matches `Commands` exhaustively (no wildcard `_` arm) so every future serve
/// command must explicitly declare whether its multi-RTX scheduler coordinates
/// via `PROCESS_PAIRED_TURN` (`GpuTurn`). All 22 multi-RTX serving families wire
/// `process_paired_turn()` / `primary_process_gpu_turn(paired)` via `SchedulerMedia`
/// and support 1-card or 2-card TP2 ASR; >2 coordinator RTX GPUs fail closed.
fn validate_sidecar_asr_tp2_support(command: &Commands) -> Result<()> {
    let Some((api, _, _)) = command_api_args(command) else {
        return Ok(());
    };
    if !api.sidecar.asr_in_process_enabled() {
        return Ok(());
    }
    match command {
        Commands::ServeNative(args) => {
            anyhow::ensure!(
                (1..=2).contains(&args.rtx_gpus),
                "in-process Qwen3-ASR sidecar (--sidecar-asr-snapshot) supports at most 2 coordinator RTX GPUs via shared TP2 GpuTurn (got --rtx-gpus {})",
                args.rtx_gpus
            );
            Ok(())
        }
        Commands::ServeDsv4(_)
        | Commands::ServeGlm(_)
        | Commands::ServeGlmf(_)
        | Commands::ServeGlm54(_)
        | Commands::ServeLing33(_)
        | Commands::ServeMimo(_)
        | Commands::ServeQwen4(_)
        | Commands::ServeQwen35(_)
        | Commands::ServeKimi(_)
        | Commands::ServeStep5(_)
        | Commands::ServeMinimax(_)
        | Commands::ServeMuseGlimmer(_)
        | Commands::ServeMuse(_)
        | Commands::ServeErgo(_)
        | Commands::ServeLing3(_)
        | Commands::ServeNemoChonk(_)
        | Commands::ServeErnie55f(_)
        | Commands::ServeInkling2(_)
        | Commands::ServeInkling2Mini(_)
        | Commands::ServeHy4f(_)
        | Commands::ServeHy4(_)
        | Commands::ServeLfm3(_) => Ok(()),
        Commands::Gateway(_)
        | Commands::Usage(_)
        | Commands::Doctor(_)
        | Commands::Plan(_)
        | Commands::Fabric(_)
        | Commands::ProgramsCheck(_)
        | Commands::Serve(_)
        | Commands::Golden(_)
        | Commands::V41Golden(_)
        | Commands::Dsv4Golden(_)
        | Commands::GlmGolden(_)
        | Commands::Lfm3Golden(_)
        | Commands::MimoGolden(_)
        | Commands::GlmfGolden(_)
        | Commands::Glm54Golden(_)
        | Commands::Ling33Golden(_)
        | Commands::Qwen4Golden(_)
        | Commands::Qwen35Golden(_)
        | Commands::Step5Golden(_)
        | Commands::KimiGolden(_)
        | Commands::MinimaxGolden(_)
        | Commands::Inkling2Golden(_)
        | Commands::Inkling2MiniGolden(_)
        | Commands::Hy4fGolden(_)
        | Commands::Hy4Golden(_)
        | Commands::ErgoGolden(_)
        | Commands::Ling3Golden(_)
        | Commands::NemoChonkGolden(_)
        | Commands::MuseGlimmerGolden(_)
        | Commands::MuseGolden(_)
        | Commands::Expertd(_)
        | Commands::Bench(_)
        | Commands::BenchRdma(_)
        | Commands::BenchRdmaRing(_)
        | Commands::BenchRemoteArena(_)
        | Commands::TransportCapabilities(_) => Ok(()),
    }
}

fn main() -> Result<()> {
    // Before any thread, tracing or CUDA: exec the AVX-512 build when this host
    // has AVX-512 and the image carries it (cuteafd_ffi::host_isa).
    let host_isa = cuteafd_ffi::host_isa::startup()?;
    // Before any worker thread: pin glibc's mmap threshold so a request's multi-megabyte
    // transients go back to the kernel on free instead of fragmenting the arenas
    // (shared::malloc_tune; CUTEAFD_MALLOC_TUNE=off keeps glibc's dynamic threshold).
    // Apply unconditionally: under the jemalloc build this still tunes glibc, which the
    // prebuilt native library (libcuteafd_native.so) uses.
    let malloc = shared::malloc_tune::apply_from_env().to_string();
    tracing_subscriber::fmt()
        .with_ansi(std::io::stderr().is_terminal())
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .with_writer(std::io::stderr)
        .init();
    tracing::info!("{host_isa}");
    tracing::info!("{malloc}");
    // Parse and resolve the CLI synchronously while still single-threaded,
    // BEFORE Tokio spawns worker threads or any CUDA call runs, so invalid
    // host-cache/sidecar invocations fail closed with zero side effects and
    // CUDA_MODULE_LOADING=EAGER is gated strictly on serving commands with an
    // active in-process sidecar (`command_api_args(&parsed.command)`).
    let Some(parsed) = parse_startup_cli(commands::family::command().get_matches())? else {
        return Ok(());
    };
    validate_command_host_cache_placement(&parsed.command)?;
    if let Some((api, family, host_placement)) = command_api_args(&parsed.command) {
        api.validate_sidecar_cpu_for_family(family, host_placement)?;
        validate_sidecar_topology(&api.sidecar, &parsed.matches)?;
        validate_sidecar_asr_tp2_support(&parsed.command)?;
        validate_sidecar_paired_turn_contract(&parsed.command, &parsed.matches)?;
        validate_sidecar_tts_tp2_support(&parsed.command)?;
    }
    if let Some(note) = configure_sidecar_cuda_module_loading(&parsed.command)? {
        tracing::info!("{note}");
    }
    // Opt-in only (CUTEAFD_DIAG_STACK_ON_TIMEOUT=1): its handler is installed before any worker thread.
    shared::stack_dump::install();
    shared::memory::push_fitq2::register_spark_receiver();
    families::glm5_flash::fitq2::push::register_push_pricer();
    families::hy4_flash::fitq2::push::register_push_pricer();
    families::glm54::startup::register_push_planner();
    families::ling33::startup::register_push_planner();
    shared::vision::worker::register_v41_vision_worker(families::deepseek_v41::v41_vision_encoder::start_worker);
    shared::qwen3_asr::register_spark_tts_worker(cuteafd_sidecar_tts::spark::start_spark_tts_worker);
    let runtime = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
    let result = shared::memory_report::finish(runtime.block_on(run(parsed)));
    shared::decode_graph::device::shutdown_traces();
    shared::speculation_trace::shutdown();
    cuteafd_ffi::memory_ledger::fault::shutdown();
    // Blocking CUDA workers cannot be cancelled; a stuck peer must not hang exit.
    runtime.shutdown_timeout(std::time::Duration::from_secs(1));
    result
}

#[cfg(test)]
#[tokio::test]
async fn occupied_serve_address_precedes_model_setup() -> Result<()> {
    let held = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let address = held.local_addr()?.to_string();
    for family in ["serve-glm54", "serve-ling33", "serve-ergo", "serve-native"] {
        let matches = commands::family::command().try_get_matches_from([
            "cuteafd", family, "--listen", &address, "--snapshot", "/missing-model",
            "--native-lib", "/missing-library",
        ])?;
        let error = run(parse_startup_cli(matches)?.unwrap()).await.unwrap_err();
        assert!(error.to_string().contains(&address), "{family}: {error:#}");
        assert_eq!(error.downcast_ref::<std::io::Error>().unwrap().kind(), std::io::ErrorKind::AddrInUse);
    }
    Ok(())
}

async fn run(parsed: ParsedStartup) -> Result<()> {
    let ParsedStartup {
        mut command,
        matches,
        selected_view,
        initial_budget,
        initial_vision,
        initial_audio,
        initial_image_cap,
        initial_fetch,
        initial_reply,
        initial_weight_budget,
        initial_graph_floor,
        initial_graph_policy,
        initial_transform,
        family_budget,
        family_vision,
        family_audio,
        family_image_cap,
        family_fetch,
        wait_policy,
        family_reply,
        family_weight_budget,
        family_graph_floor,
        family_graph_policy,
    } = parsed;
    let reply_transform = |matches: &clap::ArgMatches| matches
        .try_get_one::<cuteafd_core::spark_reply::SparkReplyTransform>("spark_reply_transform").ok().flatten().copied();
    let weight_budget_gib = family_weight_budget.or(initial_weight_budget);
    if let Commands::Plan(args) = &mut command {
        args.coordinator_weight_budget_gib = weight_budget_gib;
    } else if let Some(gib) = weight_budget_gib {
        let bytes = cuteafd_loader_plan::plan::budget_bytes("--coordinator-weight-budget-gib", gib)?;
        shared::memory::budget::set_resident_weight_limit(cuteafd_loader_placement::placement::ResidentWeights(bytes))?;
    }
    // After generic family resolution and weight-budget validation, before global
    // one-shot setup, reading snapshot config.json, monitors, sidecars, device setup
    // or Spark push. Clap supplies the default too, whether String or SocketAddr.
    let listener = if command_api_args(&command).is_some() {
        let address = matches.subcommand()
            .and_then(|(_, args)| args.get_raw("listen")?.next()?.to_str())
            .context("missing serve listen address")?;
        Some(shared::api::LoadingListener::bind(address).await?)
    } else {
        None
    };
    let loading = || listener.context("serve command missing its bound listener");
    // Spanning graph sites always prewarm, so `off` is safe on every layout (#2303).
    let no_prewarm = initial_graph_policy.0 || family_graph_policy.0;
    let donor_always = initial_graph_policy.1 || family_graph_policy.1;
    let donor_cold_lag = initial_graph_policy.2.max(family_graph_policy.2);
    shared::decode_graph::configure(no_prewarm, donor_always, donor_cold_lag)?;
    if let Some((role, directory)) = shared::memory_report::dump_location(&matches) {
        let host = std::env::var("CUTEAFD_PROFILE_HOST").unwrap_or_else(|_| {
            std::env::var("HOSTNAME").map(|name| format!("container {name}")).unwrap_or_else(|_| "unknown".into())
        });
        if let Err(error) = cuteafd_ffi::memory_ledger::fault::initialize(&directory, &host, &role) {
            tracing::error!(%error, directory = %directory.display(), "memory failure dump unavailable: cannot preopen spool");
        }
    } else if matches.subcommand_name().is_some_and(|name| name == "expertd-native" || name.starts_with("serve")) {
        tracing::warn!("memory failure dump unavailable: no configured instance usage directory or profile output directory");
    }
    select_command_attention(&mut command, selected_view)?;
    resolve_command_attention_precision(&mut command)?;
    let reply = cuteafd_core::spark_reply::SparkReplyFormats {
        prefill: family_reply.prefill.or(initial_reply.prefill),
        decode: family_reply.decode.or(initial_reply.decode),
    };
    // A Spark worker follows its coordinator, and the planner checks its checkpoint's family.
    anyhow::ensure!(!reply.selects_ergo_format() || matches!(command, Commands::ServeErgo(_) | Commands::ErgoGolden(_)
        | Commands::Expertd(_) | Commands::Plan(_)), cuteafd_core::spark_reply::ERGO_FORMATS);
    cuteafd_core::spark_reply::set_requested(reply).map_err(anyhow::Error::msg)?;
    // The planner refuses with its checkpoint's family, and serve-ergo, ergo-golden and every Spark
    // worker with their checkpoint's view (`ErgoPartialPolicy::resolve`, or the worker's
    // family); every other command here.
    let transform = reply_transform(&matches).or(initial_transform);
    if !matches!(command, Commands::Plan(_) | Commands::ServeErgo(_) | Commands::ErgoGolden(_) | Commands::Expertd(_)) {
        transform.unwrap_or_default().admit(None, reply)?;
    }
    cuteafd_core::spark_reply::set_requested_transform(transform).map_err(anyhow::Error::msg)?;
    // Read by the coordinator and every Spark worker from the same keys.
    cuteafd_transport::wait_policy::set_wait_policy(wait_policy)?;
    if let Some((_, options)) = matches.subcommand() {
        if let Ok(Some(path)) = options.try_get_one::<std::path::PathBuf>("native_lib") {
            cuteafd_transport::set_verbs_host_native_library_path(path.clone())?;
        }
    }
    let vision = if matches!(&command, Commands::ServeQwen4(_)) {
        resolve_qwen_vision(family_vision, initial_vision)
    } else {
        resolve_vision(family_vision, initial_vision)
    };
    // GLM 5.3 Flash: automatic vision serves text when the checkpoint's own chat template cannot
    // mark images. Planner-resolved peers are an explicit placement and keep serving's refusal.
    let vision = match &mut command {
        Commands::ServeGlmf(args) => {
            let view = args.engine.attention.selected_view.as_ref().context("selected Flash view")?;
            let (vision, note) = if args.vision_peers.is_none() {
                families::glm5_flash::serve::auto_vision_view(vision, &view, args.chat_template_from.as_deref())?
            } else { (vision, None) };
            if let Some(note) = note { tracing::warn!("{note}"); }
            vision
        }
        _ => vision,
    };
    let audio_selection = family_audio.or(initial_audio);
    let requested_audio = audio_selection.unwrap_or(cuteafd_loader_plan::plan::MediaMode::Auto);
    let (vision, audio) = if let Commands::ServeNative(args) = &mut command {
        args.resolve_vision_gpu(vision)?;
        (vision, cuteafd_loader_plan::plan::v41_audio(audio_selection)?)
    } else if let Commands::Plan(args) = &mut command {
        args.vision = vision;
        args.audio = requested_audio;
        (vision, requested_audio)
    } else {
        resolve_serve_media(&mut command, vision, requested_audio)?
    };
    cuteafd_api::openai::set_media_input_policy(vision != cuteafd_loader_plan::plan::MediaMode::Off,
        audio != cuteafd_loader_plan::plan::MediaMode::Off);
    cuteafd_api::openai::media::set_preparation_policy(
        family_image_cap.or(initial_image_cap).map(|cap| cap as usize),
        family_fetch.or(initial_fetch).unwrap_or(cuteafd_api::openai::media::ImageUrlFetch::Public))?;
    let memory = family_budget.or(initial_budget);
    let mut policy = memory.policy();
    policy.validate()?;
    if let Commands::Plan(args) = &mut command {
        args.memory = memory;
        policy.unsampled_cards = args.card_memory_sample.is_none();
    } else if let Some(cap) = policy.gpu_cap {
        anyhow::ensure!(matches!(&command, Commands::ServeNative(_) | Commands::ServeLfm3(_) | Commands::ServeMimo(_)
            | Commands::ServeQwen4(_) | Commands::ServeQwen35(_) | Commands::ServeKimi(_) | Commands::ServeMinimax(_) | Commands::ServeErgo(_) | Commands::ServeLing3(_) | Commands::ServeNemoChonk(_) | Commands::ServeErnie55f(_) | Commands::ServeInkling2(_) | Commands::ServeInkling2Mini(_) | Commands::ServeHy4f(_) | Commands::ServeHy4(_) | Commands::ServeStep5(_) | Commands::ServeMuseGlimmer(_) | Commands::ServeMuse(_) | Commands::ServeGlmf(_) | Commands::ServeGlm54(_) | Commands::ServeLing33(_) | Commands::ServeGlm(_)
            | Commands::ServeDsv4(_) | Commands::V41Golden(_) | Commands::Dsv4Golden(_) | Commands::GlmGolden(_)
            | Commands::Lfm3Golden(_) | Commands::MimoGolden(_) | Commands::GlmfGolden(_) | Commands::Glm54Golden(_) | Commands::Ling33Golden(_) | Commands::Qwen4Golden(_) | Commands::Qwen35Golden(_) | Commands::Step5Golden(_) | Commands::KimiGolden(_) | Commands::MinimaxGolden(_) | Commands::Inkling2Golden(_) | Commands::Inkling2MiniGolden(_) | Commands::Hy4fGolden(_) | Commands::Hy4Golden(_) | Commands::ErgoGolden(_) | Commands::Ling3Golden(_) | Commands::NemoChonkGolden(_) | Commands::MuseGolden(_)),
            "--gpu-memory-cap applies only to coordinator serve/golden and plan commands");
        cuteafd_ffi::set_coordinator_gpu_budget(cap)?;
        tracing::info!(bytes = cap, "installed per-GPU memory cap; SM count and L2 unchanged");
    }
    policy.install().map_err(anyhow::Error::msg)?;
    let carveout = memory.spark_carveout != Some(cli::SparkCarveout::Off);
    cuteafd_ffi::attic::set_enabled(carveout);
    cuteafd_loader_placement::serving_capacity::spark_memory::set_carveout_enabled(carveout);
    // Resolve the environment only after generic serve/golden's family reparse:
    // an environment fallback must not overwrite an explicit outer CLI value.
    let graph_floor = family_graph_floor.or(initial_graph_floor).or(
        std::env::var("CUTEAFD_GRAPH_DISABLE_LOW_MEM").map(Some).or_else(|error| match error {
            std::env::VarError::NotPresent => Ok(None),
            error => Err(error),
        })?);
    shared::decode_graph::device::set_physical_floor(graph_floor.clone())?;
    shared::memory_report::register_inputs(&matches, &policy, weight_budget_gib);
    // A serve command's resolved options, for the server's benchmark reports.
    commands::bench::capture(&matches, memory, graph_floor.as_deref())?;
    // Memory ledger reports for the long-running roles (device use by category).
    match &command {
        Commands::Expertd(_) => {
            shared::memory_report::monitor("expertd", std::time::Duration::from_secs(10));
            shared::thermal::monitor("expertd");
        }
        Commands::ServeNative(_) | Commands::ServeLfm3(_) | Commands::ServeMimo(_) | Commands::ServeQwen4(_) | Commands::ServeQwen35(_) | Commands::ServeKimi(_) | Commands::ServeMinimax(_) | Commands::ServeErgo(_) | Commands::ServeLing3(_) | Commands::ServeNemoChonk(_) | Commands::ServeErnie55f(_) | Commands::ServeInkling2(_) | Commands::ServeInkling2Mini(_) | Commands::ServeHy4f(_) | Commands::ServeHy4(_) | Commands::ServeStep5(_) | Commands::ServeMuseGlimmer(_) | Commands::ServeMuse(_) | Commands::ServeGlmf(_) | Commands::ServeGlm54(_) | Commands::ServeLing33(_)
        | Commands::ServeGlm(_) | Commands::ServeDsv4(_) => {
            shared::host_heap::start();
            tracing::info!(target: "cuteafd::fabric", source = "sparknest", status = cuteafd_transport::traffic::storage_status(), "local storage traffic source");
            shared::memory_report::monitor("coordinator", std::time::Duration::from_secs(10));
            shared::thermal::monitor("coordinator");
        }
        _ => {}
    }
    // Opt-in in-process sidecars (LFM3, Qwen3-ASR, and/or Qwen3-TTS):
    // - Static mode (`ELASTIC_VMM=off`, default, plus static ASR/TTS): boot BEFORE the primary
    //   family loads so all engines share one CUDA context and primary pre-weight admission sees
    //   every sidecar's exact resident VRAM footprint (off by default -> zero overhead).
    // - Track 5 elastic VMM (`ELASTIC_VMM=on`, `Qwen4` ONLY): prepares LFM3's fixed-offset virtual
    //   arena plan and pinned host weight mirror budget on CPU (0 B VRAM allocated), handing it to
    //   `serve-qwen4` so `Qwen4` owns `NativeElasticVmmPool`, reserves `sidecar_va["lfm3"]`,
    //   spawns LFM3 on its independent thread, and executes deterministic bounded shutdown on exit.
    let mut _sidecar_turn_guard = None;
    let mut _sidecar_lfm3_runtime = None;
    let mut _sidecar_asr_runtime = None;
    let mut _sidecar_asr_remote_runtime = None;
    let mut _sidecar_tts_remote_runtime = None;
    let mut sidecar_tts_runtime = None;
    let mut _sidecar_registration = None;
    let mut _elastic_plan_guard = None;
    if let Some((api, family, host_placement)) = command_api_args(&command) {
        let sidecar = &api.sidecar;
        if sidecar.enabled() || sidecar.elastic_vmm_enabled() {
            api.validate_sidecar_cpu_for_family(family, host_placement)?;
            validate_sidecar_topology(sidecar, &matches)?;
            validate_sidecar_asr_tp2_support(&command)?;
            validate_sidecar_paired_turn_contract(&command, &matches)?;
            validate_sidecar_tts_tp2_support(&command)?;
            if sidecar.in_process_enabled() || sidecar.elastic_vmm_enabled() {
                let loading = std::env::var("CUDA_MODULE_LOADING").unwrap_or_default();
                anyhow::ensure!(
                    loading.trim().eq_ignore_ascii_case("EAGER"),
                    "in-process sidecar / elastic VMM requires CUDA_MODULE_LOADING=EAGER (got {:?}); \
                     unset CUDA_MODULE_LOADING or set CUDA_MODULE_LOADING=EAGER",
                    loading
                );
            }
        }
        if sidecar.enabled() {
            let sub_matches = matches.subcommand().map(|(_, sub)| sub);
            let native_lib = sub_matches
                .and_then(|sub| sub.try_get_one::<std::path::PathBuf>("native_lib").ok().flatten().cloned())
                .unwrap_or_else(|| std::path::PathBuf::from("/opt/cuteafd/lib/libcuteafd_native.so"));
            let manifest = sub_matches
                .and_then(|sub| sub.try_get_one::<std::path::PathBuf>("manifest").ok().flatten().cloned())
                .unwrap_or_else(|| std::path::PathBuf::from("/opt/cuteafd/share/PROGRAMS.json"));
            let devices = coordinator_devices(&matches);
            let default_device = devices[0];
            // Only allocate/install coordinator GpuTurn when an IN-PROCESS RTX sidecar is active
            // on a paired TP2 coordinator; remote Spark sidecars never contend on RTX GpuTurn.
            let gpu_turn = (sidecar.in_process_enabled() && command_is_paired_rtx(&command))
                .then(|| std::sync::Arc::new(shared::gpu_turn::GpuTurn::new()));
            _sidecar_turn_guard = gpu_turn
                .as_ref()
                .map(|turn| shared::gpu_turn::install_process_paired_turn(std::sync::Arc::clone(turn)));
            let mut entries = Vec::new();
            let mut elastic_plans = Vec::new();
            let elastic_cfg = sidecar.elastic_vmm_config();
            if sidecar.lfm3_enabled() {
                let spec = families::lfm3::serve::InProcessSidecarSpec::from_args(
                    sidecar,
                    native_lib.clone(),
                    manifest,
                    default_device,
                )?;
                if sidecar.elastic_vmm_enabled() {
                    elastic_plans.push(families::lfm3::serve::prepare_elastic_sidecar_plan(
                        spec,
                        elastic_cfg,
                    )?);
                } else {
                    let running = families::lfm3::serve::spawn_in_process_sidecar(
                        spec.with_gpu_turn(gpu_turn.clone()),
                    )
                    .await?;
                    entries.push(running.entry());
                    _sidecar_lfm3_runtime = Some(running);
                }
            }
            if sidecar.asr_remote_enabled() {
                let spec = shared::qwen3_asr::RemoteSparkAsrSpec::from_args(sidecar)?;
                let running =
                    shared::qwen3_asr::connect_remote_spark_asr_sidecar_with_reconcile(spec, false)
                        .await?;
                entries.push(running.entry());
                _sidecar_asr_remote_runtime = Some(running);
            } else if sidecar.asr_in_process_enabled() {
                let spec = shared::qwen3_asr::InProcessAsrSidecarSpec::from_args(
                    sidecar,
                    native_lib.clone(),
                    default_device,
                )?;
                if sidecar.elastic_vmm_enabled() {
                    elastic_plans.push(shared::qwen3_asr::prepare_elastic_asr_sidecar_plan(
                        spec,
                        elastic_cfg,
                    )?);
                } else {
                    let running = shared::qwen3_asr::spawn_in_process_asr_sidecar(
                        spec.with_gpu_turn(gpu_turn.clone()),
                    )
                    .await?;
                    entries.push(running.entry());
                    _sidecar_asr_runtime = Some(running);
                }
            }
            if sidecar.tts_remote_enabled() {
                let spec = cuteafd_sidecar_tts::spark::RemoteSparkTtsSpec::from_args(sidecar)?;
                let running =
                    cuteafd_sidecar_tts::spark::connect_remote_spark_tts_sidecar_with_reconcile(
                        spec, false,
                    )
                    .await?;
                entries.push(running.entry());
                _sidecar_tts_remote_runtime = Some(running);
            } else if sidecar.tts_in_process_enabled() {
                let spec = cuteafd_sidecar_tts::serve::InProcessTtsSidecarSpec::from_args(
                    sidecar,
                    native_lib,
                    default_device,
                )?;
                if sidecar.elastic_vmm_enabled() {
                    elastic_plans.push(cuteafd_sidecar_tts::serve::prepare_elastic_tts_sidecar_plan(
                        spec,
                        elastic_cfg,
                    )?);
                } else {
                    let running = cuteafd_sidecar_tts::serve::spawn_in_process_tts_sidecar(
                        spec.with_gpu_turn(gpu_turn),
                    )
                    .await?;
                    entries.push(running.entry());
                    sidecar_tts_runtime = Some(running);
                }
            }
            if !elastic_plans.is_empty() {
                _elastic_plan_guard =
                    Some(shared::elastic_vmm::install_elastic_sidecar_plans(elastic_plans));
            }
            if sidecar.in_process_enabled() && !sidecar.elastic_vmm_enabled() {
                shared::memory_report::reconcile::install_static_sidecar_graph_growth(&devices)?;
            }
            {
                let mut remote_connected = Vec::new();
                if let Some(asr) = _sidecar_asr_remote_runtime.as_ref() {
                    remote_connected.push((asr.probe(), asr.preweight_owner(), asr.dedicated()));
                }
                if let Some(tts) = _sidecar_tts_remote_runtime.as_ref() {
                    remote_connected.push((tts.probe(), tts.preweight_owner(), tts.dedicated()));
                }
                finalize_remote_spark_sidecars(&remote_connected)?;
            }
            if !entries.is_empty() {
                let guard = shared::api::install_process_sidecars(entries)?;
                _sidecar_registration = Some(guard);
            }
        }
    }
    let result = match command {
        Commands::Serve(_) | Commands::Golden(_) => unreachable!("resolved to a family command above"),
        Commands::Gateway(args) => commands::gateway::run(args).await,
        Commands::Usage(args) => commands::usage::run(args).await,
        Commands::Doctor(args) => run_doctor(args),
        Commands::Plan(args) => run_plan(args),
        Commands::ProgramsCheck(args) => commands::programs_check::run(args),
        Commands::V41Golden(args) => families::deepseek_v41::v41_golden::run_golden(args).await,
        Commands::Dsv4Golden(args) => families::deepseek_v4::run_golden(args).await,
        Commands::GlmGolden(args) => families::glm5::run_golden(args).await,
        Commands::MimoGolden(args) => families::mimo_v2::run_golden(args).await,
        Commands::ServeMimo(args) => families::mimo_v2::serve::run_serve(args, loading()?).await,
        Commands::GlmfGolden(args) => families::glm5_flash::run_golden(args).await,
        Commands::Qwen4Golden(args) => families::qwen4::run_golden(args).await,
        Commands::Qwen35Golden(args) => families::qwen3_5::run_golden(args).await,
        Commands::Step5Golden(args) => families::step5::golden::run_golden(args).await,
        Commands::KimiGolden(args) => families::kimi_k3::golden::run_golden(args).await,
        Commands::MinimaxGolden(args) => families::minimax_m3::golden::run_golden(args).await,
        Commands::Inkling2Golden(args) => families::inkling2::golden::run_golden(args).await,
        Commands::Inkling2MiniGolden(args) => families::inkling2_mini::golden::run_golden(args).await,
        Commands::Hy4fGolden(args) => families::hy4_flash::golden::run_golden(args).await,
        Commands::ServeHy4f(args) => families::hy4_flash::serve::run(args, loading()?).await,
        Commands::ServeLfm3(args) => families::lfm3::serve::run(args, loading()?).await,
        Commands::Lfm3Golden(args) => families::lfm3::golden::run(args),
        Commands::Hy4Golden(args) => families::hy4::golden::run_golden(args).await,
        Commands::ServeHy4(args) => families::hy4::serve::run(args, loading()?).await,
        Commands::ServeErgo(args) => families::ergo::serve::run(args, loading()?).await,
        Commands::ServeLing3(args) => families::ling3::serve::run(args, loading()?).await,
        Commands::Ling3Golden(args) => families::ling3::golden::run_golden(args).await,
        Commands::ServeNemoChonk(args) => families::nemochonk::serve::run(args, loading()?).await,
        Commands::NemoChonkGolden(args) => families::nemochonk::golden::run_golden(args).await,
        Commands::ErgoGolden(args) => families::ergo::golden::run_golden(args).await,
        Commands::ServeErnie55f(args) => families::ernie55_flash::serve::run(args, loading()?).await,
        Commands::ServeInkling2(args) => families::inkling2::serve::run(args, loading()?).await,
        Commands::ServeInkling2Mini(args) => families::inkling2_mini::serve::run(args, loading()?).await,
        Commands::ServeMinimax(args) => families::minimax_m3::serve::run(args, loading()?).await,
        Commands::ServeKimi(args) => families::kimi_k3::serve::run(args, loading()?).await,
        Commands::ServeStep5(args) => families::step5::serve::run_serve(args, loading()?).await,
        Commands::ServeMuseGlimmer(args) => families::muse_glimmer::serve::run(args, loading()?).await,
        Commands::MuseGlimmerGolden(args) => families::muse_glimmer::golden::run(args).await,
        Commands::ServeMuse(args) => families::muse_spark::serve::run(args, loading()?).await,
        Commands::MuseGolden(args) => families::muse_spark::packed_check::run(args).await,
        Commands::ServeQwen35(args) => families::qwen3_5::serve::run_serve(args, loading()?).await,
        Commands::ServeQwen4(args) => families::qwen4::serve::run_serve(args, loading()?).await,
        Commands::ServeGlmf(args) => families::glm5_flash::serve::run_serve(args, loading()?).await,
        Commands::ServeGlm54(args) => families::glm54::serve::run(args, loading()?).await,
        Commands::Glm54Golden(args) => families::glm54::golden::run_golden(args).await,
        Commands::ServeLing33(args) => families::ling33::serve::run(args, loading()?).await,
        Commands::Ling33Golden(args) => families::ling33::golden::run_golden(args).await,
        Commands::ServeGlm(args) => families::glm5::serve::run_serve(args, loading()?).await,
        Commands::ServeDsv4(args) => families::deepseek_v4::serve::run_serve(args, loading()?).await,
        Commands::Fabric(args) => {
            let report = cuteafd_transport::fabric::discover()?;
            let landings = shared::spark_intake::fabric_probe(args.native_lib.as_deref(), args.device,
                args.landing_warmup, args.landing_repeats, args.landing_peer);
            let landing = &landings[0];
            let p2p = args.p2p.then(|| shared::peer_probe::run(args.native_lib.as_deref(), &args.p2p_devices,
                &args.p2p_bytes));
            if args.json {
                let mut value = serde_json::to_value(&report)?;
                value["gpu_landing"] = serde_json::to_value(landing)?;
                value["gpu_landing_repeats"] = serde_json::to_value(&landings)?;
                if let Some(p2p) = &p2p {
                    value["p2p"] = serde_json::to_value(p2p)?;
                }
                println!("{}", serde_json::to_string_pretty(&value)?);
            } else {
                for port in &report.ports {
                    println!(
                        "{} port {}: {} {} {:.0} Gb/s, PCIe {}, netdev {}, RoCE v2 {:?}, subnets {:?}",
                        port.device,
                        port.port,
                        if port.active { "active" } else { "down" },
                        port.link_layer,
                        port.link_gbps,
                        port.pci.as_ref().map_or("?".into(), |pci| format!("{} GT/s x{} ({:.0} Gb/s)", pci.gts, pci.width, pci.gbps())),
                        port.netdev.as_deref().unwrap_or("-"),
                        port.roce_v2.iter().map(|(_, address)| address).collect::<Vec<_>>(),
                        port.subnets,
                    );
                }
                println!("{}", report.summary());
                for landing in &landings {
                    println!("{}", landing.summary());
                }
                if let Some(p2p) = &p2p {
                    print!("{}", p2p.table());
                }
            }
            Ok(())
        }
        Commands::Expertd(args) => shared::experts::service::run(args).await,
        Commands::ServeNative(args) => families::deepseek_v41::v41_native_serve::run(args, loading()?).await,
        Commands::Bench(args) => tokio::task::spawn_blocking(move || commands::bench::run(args)).await?,
        Commands::BenchRdma(args) => run_bench_rdma(args),
        Commands::BenchRdmaRing(args) => run_bench_rdma_ring(args),
        Commands::BenchRemoteArena(args) => run_bench_remote_arena(args),
        Commands::TransportCapabilities(args) => run_transport_capabilities(args),
    };
    drop(_sidecar_registration);
    if let Some(tts) = sidecar_tts_runtime.take() {
        tts.shutdown().await;
    }
    result
}

pub(crate) fn command_probe(program: &str, args: &[&str]) -> Probe {
    match Command::new(program).args(args).output() {
        Ok(output) => {
            let mut text = String::new();
            text.push_str(&String::from_utf8_lossy(&output.stdout));
            text.push_str(&String::from_utf8_lossy(&output.stderr));
            Probe {
                ok: output.status.success(),
                output: text.trim().to_owned(),
            }
        }
        Err(err) => Probe {
            ok: false,
            output: err.to_string(),
        },
    }
}
