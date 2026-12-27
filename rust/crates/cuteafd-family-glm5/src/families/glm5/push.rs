//! GLM coordinator target and drafter records through the shared push ranks.
use crate::shared::{experts::rtx::dense as coordinator_dense, memory::device::Device};
use anyhow::Result;

/// Each GPU's dense plan and destination, ranks `sparks..`.
#[allow(clippy::type_complexity)]
pub fn plan_ranks<'a>(snapshot: &std::path::Path, records: coordinator_dense::Records,
    devices: &[Device<'a>], sparks: usize, facts: &cuteafd_loader_placement::placement::planner::Facts)
    -> Result<(Vec<crate::shared::experts::rtx::push::DensePlan>, Vec<coordinator_dense::DenseArena<'a>>)> {
    let group = coordinator_dense::plan_records(snapshot, records, devices, sparks)?;
    for (rank, plan) in group.0.iter().enumerate() {
        let id = format!("glm.load.push.dense.{rank}");
        let admitted = facts.allocations.iter().find(|a| a.id == id).map_or(0, |a| a.bytes);
        let recorded = plan.host_staging.bytes()? as u64;
        anyhow::ensure!(admitted == recorded,
            "GLM dense push rank {rank} staging differs from admission: {recorded} != {admitted}");
    }
    Ok(group)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::speculation::{dflash::DflashConfig, weights::Source};
    use cuteafd_ffi::CuteafdDeviceBuffer;
    use cuteafd_loader_placement::{plan::testing::t, plan::testing::write_safetensors};

    #[test]
    fn native_shared_owners_are_retained_across_the_recorded_group_commit() {
        let source = include_str!("mod.rs");
        let native = source.split("fn load_native<'s>").nth(1).unwrap()
            .split("/// The row-FP8 embedding").next().unwrap();
        let recorder = native.find("Recorder::start(push.is_some())").unwrap();
        let shared = native.find("NativeExperts::load_admitted").unwrap();
        let finish = native.find("native push recorder").unwrap();
        let delivery = native.find("push.receive_with").unwrap();
        assert!(recorder < shared && shared < finish && finish < delivery);
        assert!(native.contains("planned_drafter, shared)"));
    }

    #[test]
    fn peer_router_replicas_join_dense_delivery_before_engine_publication() {
        let source = include_str!("mod.rs");
        let planning = source.split("let mut plan_dense =").nth(1).unwrap()
            .split("let admission =").next().unwrap();
        assert!(planning.find("planning.peer_routers").unwrap() < planning.find("sink.take()").unwrap());
        let native = source.split("fn load_native<'s>").nth(1).unwrap();
        assert!(native.find("loader.peer_routers").unwrap() < native.find("native push recorder").unwrap());
        let publication = source.split("let mut engine = engine::GlmEngine::new").nth(1).unwrap()
            .split("if owners.is_some()").next().unwrap();
        assert!(!publication.contains("peer_routers"));
        assert!(!include_str!("weights.rs").split("pub fn peer_routers").nth(1).unwrap()
            .split("fn raw").next().unwrap().contains("arenas: None"));
    }

    #[test]
    fn glm_dflash_source_plan_joins_target_and_draft_repositories_on_one_rank() -> Result<()> {
        let root = tempfile::tempdir()?;
        let target = root.path().join("models--glm53/snapshots/target");
        let draft = root.path().join("models--glm53-dflash2/snapshots/draft");
        std::fs::create_dir_all(&target)?;
        std::fs::create_dir_all(&draft)?;
        let cfg = DflashConfig { hidden: 128, intermediate: 128, layers: 2,
            heads: 1, kv_heads: 1, head_dim: 128, eps: 1e-6, theta: 10000., block: 8,
            group: 16, mask_token: 0, rank: 256, taps: vec![0], vocab: 16,
            window: 2048, row_window: false, sample_from_anchor: false, post_selector_softcap: None, head_logit_multiplier: None, causal: false };
        let shapes = cfg.tensor_shapes();
        write_safetensors(&draft.join("model.safetensors"), &shapes.iter()
            .map(|(name, shape)| t(name.clone(), "BF16", shape)).collect::<Vec<_>>());
        write_safetensors(&target.join("model.safetensors"), &[t("model.norm.weight", "BF16", &[128])]);
        let draft_source = Source::open(&draft)?;
        let target_source = Source::open(&target)?;
        let rects = std::iter::once(target_source.rect("model.norm.weight", &[128])?)
            .chain(shapes.iter().map(|(name, shape)| draft_source.rect(name, shape))
                .collect::<Result<Vec<_>>>()?);
        let operands = rects.map(|rect| {
            let bytes = rect.bytes();
            coordinator_dense::Operand { device: 1, bytes, lands: vec![(rect, 0)],
                buffer: CuteafdDeviceBuffer { bytes, device_id: 1, ..Default::default() } }
        }).collect();
        let layout = coordinator_dense::RankLayout::new(operands, Vec::new(), 1)?;
        let plan = layout.checked(root.path(), 8, 7)?;
        let draft_bytes = shapes.iter().map(|(_, shape)| shape.iter().product::<usize>() * 2).sum::<usize>();
        assert_eq!(plan.totals.rank_bytes[7], (256 + draft_bytes) as u64);
        assert_eq!(plan.plan.files.len(), 2);
        assert!(plan.plan.files.iter().any(|file| file.starts_with("models--glm53/")));
        assert!(plan.plan.files.iter().any(|file| file.starts_with("models--glm53-dflash2/")));
        assert!(plan.plan.entries.iter().all(|entry| entry.rank == 7));
        let names = layout.operands.iter().flat_map(|(_, o)| o.lands.iter().map(|(r, _)| &r.name))
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(names.len(), shapes.len() + 1);
        for (name, _) in &shapes { assert!(names.contains(name), "missing draft source {name}"); }
        Ok(())
    }
}
