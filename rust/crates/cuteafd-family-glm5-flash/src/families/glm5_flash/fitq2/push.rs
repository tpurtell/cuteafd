//! TP2 backbone delivery uses exactly the mounted dense ranks and their solved MLA placement.
use super::*;
pub(super) mod group;
pub use group::register_push_pricer;
use crate::shared::memory::push_fitq2_dense::{
    self, DenseContract, DenseHostDemand, Initializer, Selection, Slice,
};
use cuteafd_loader_glm5_flash::{
    families::glm5_flash::{GlmNextConfig, core},
    plan::families::glm5_flash::fitq2::{self, EMBEDDING},
};
use cuteafd_loader_placement::{
    formats::fitq2::{DenseProjectionStaging, PhysicalPart},
    placement::AttentionPlacement,
    plan::checkpoint::CheckpointView,
};

fn bytes(part: &PhysicalPart, start: usize, len: usize) -> Result<Slice> {
    Ok(Slice {
        part: part.clone(),
        stride: usize::try_from(part.byte_length)?,
        rows: 0..1,
        columns: start
            ..start
                .checked_add(len)
                .context("GLM Flash exact slice overflow")?,
    })
}

fn a_log(raw: &[u8], heads: usize, start: usize, out: &mut [u8]) -> Result<()> {
    cuteafd_loader_placement::kda::validate_a_log(raw, heads)?;
    let end = start
        .checked_add(out.len())
        .context("GLM Flash A_log slice overflow")?;
    ensure!(
        start % 4 == 0 && end <= heads * 4,
        "GLM Flash A_log slice outside live heads"
    );
    out.copy_from_slice(
        raw.get(start..end)
            .context("GLM Flash A_log source too short")?,
    );
    Ok(())
}

#[test]
fn glmf_dense_push_refuses_invalid_a_log_slice() {
    let raw = cuteafd_loader_io::formats::fitq2::fixture::patterned_bytes(7, "F32", 16);
    let mut out = [0u8; 8];
    a_log(&raw, 4, 8, &mut out).unwrap();
    for start in [2, 12, usize::MAX] {
        assert!(a_log(&raw, 4, start, &mut out).is_err());
    }
}

fn select(plan: &DenseRank<'_>) -> Result<BTreeMap<String, Selection>> {
    let mut selected = BTreeMap::new();
    let mut add = |name: &str, sources, initialize| -> Result<()> {
        ensure!(
            selected
                .insert(
                    name.to_owned(),
                    Selection {
                        sources,
                        initialize
                    }
                )
                .is_none(),
            "duplicate GLM Flash operand {name}"
        );
        Ok(())
    };
    for t in plan.exact() {
        add(
            &t.record_name,
            vec![bytes(&t.part, 0, t.part.byte_length.try_into()?)?],
            None,
        )?;
    }
    for view in plan.packed() {
        let mut sources = Vec::new();
        let mut init = None;
        for p in &view.parts {
            let part = &p.source.part;
            if let Some(heads) = p.heads {
                // The inactive tail must be positive zero even when this rank owns only a prefix.
                sources.push(bytes(part, 0, part.byte_length.try_into()?)?);
                let start = p.offset;
                init = Some(Initializer::from_host_f32(move |raw, out| {
                    a_log(raw, heads, start, out)
                }));
            } else if p.widen {
                sources.push(bytes(part, p.offset, p.bytes / 2)?);
                init = Some(if view.parts.iter().all(|part| part.widen) {
                    Initializer::WidenBf16
                } else {
                    Initializer::F32Pieces
                });
            } else {
                sources.push(bytes(part, p.offset, p.bytes)?);
            }
        }
        add(&view.name, sources, init)?;
    }
    for a in plan.absorptions() {
        let (latent, nope) = (a.latent, a.nope);
        let key = nope * latent * 2;
        let stride = key + a.value * latent * 2;
        let first = a.rows.start / (nope + a.value);
        let head = |columns| {
            vec![Slice {
                part: a.source.part.clone(),
                stride,
                rows: first..first + a.heads,
                columns,
            }]
        };
        add(
            &a.uk.0,
            head(0..key),
            Some(Initializer::new(key, move |_, src, dst| {
                for n in 0..nope {
                    for l in 0..latent {
                        let (from, to) = ((n * latent + l) * 2, (l * nope + n) * 2);
                        dst[to..to + 2].copy_from_slice(&src[from..from + 2]);
                    }
                }
                Ok(())
            })),
        )?;
        add(&a.uv.0, head(key..stride), None)?;
    }
    Ok(selected)
}

#[cfg(test)]
fn with_contract<T>(
    view: &CheckpointView,
    mla_owners: Option<&[u8]>,
    embedding_rank: usize,
    use_plan: impl FnOnce(&[DenseRank<'_>; 2], DenseContract<'_>, [DenseHostDemand; 2]) -> Result<T>,
) -> Result<T> {
    let attention = if mla_owners.is_some() {
        AttentionPlacement::Layers
    } else {
        AttentionPlacement::Heads
    };
    let rank = |n| {
        DenseRank::prepared(view, n, 2, mla_owners, embedding_rank)?
            .context("empty GLM Flash FITQ rank")
    };
    let plans = [rank(0)?, rank(1)?];
    planned(view, attention, &plans, |contract, demand| {
        use_plan(&plans, contract, demand)
    })
}

fn planned<T>(
    view: &CheckpointView,
    attention: AttentionPlacement,
    plans: &[DenseRank<'_>; 2],
    use_plan: impl FnOnce(DenseContract<'_>, [DenseHostDemand; 2]) -> Result<T>,
) -> Result<T> {
    let cfg = GlmNextConfig::from_hf(&view.config()?)?;
    let mut expected = core::expected(&cfg);
    expected.insert(EMBEDDING.into(), vec![cfg.vocab_size, cfg.hidden]);
    let split = |stem: &str| fitq2::split(&cfg, stem, attention);
    let selection = |source: &CheckpointView, n: usize, staging: &[DenseProjectionStaging]| {
        let plan = plans.get(n).context("invalid GLM Flash push rank")?;
        ensure!(
            source.snapshot() == plan.snapshot()
                && source.fingerprint() == view.fingerprint()
                && staging == plan.projections(),
            "GLM Flash push rank {n} differs from dense admission"
        );
        select(plan)
    };
    let contract = DenseContract {
        expected: &expected,
        widths: core::NATIVE_CORE_WIDTHS,
        selection: Some(&selection),
        split: &split,
    };
    let demand = push_fitq2_dense::host_demand(
        view,
        &plans.each_ref().map(|p| p.layout().clone()),
        Some(&contract),
    )?;
    use_plan(contract, demand)
}

#[cfg(test)]
pub(super) use crate::shared::placement::fitq2_fixture::mark_namespace;

#[test]
fn glmf_dense_push_matches_mount() -> Result<()> {
    use crate::shared::fitq2_staging::HostArenaSink;
    use cuteafd_loader_placement::{
        formats::fitq2::{ExpertTileOrder, plan_routed_layer_staging},
        plan::checkpoint::CoreView,
    };
    let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.configure_memory(&library, 0, 1 << 30)?;
    fixture.immediate_copies(&library)?;
    for encoded in [false, true] {
        let dir = tempfile::tempdir_in(fixture.directory())?;
        let root = dir.path();
        fitq2::generate_dense_checkpoint(root)?;
        fitq2::add_fp32_operands(root, "BF16");
        if encoded {
            fitq2::store_embedding(root, true);
            fitq2::store_head(root, true);
            // One convolution source stored at output precision between BF16 neighbors.
            use cuteafd_loader_io::formats::fitq2::fixture::{edit_package, patterned_bytes};
            edit_package(root, [EMBEDDING, HEAD], |records| {
                let (_, (metadata, parts)) = records
                    .get_mut("model.language_model.layers.0.self_attn.k_conv1d.weight")
                    .unwrap();
                metadata["dtype"] = "F32".into();
                let part = &mut parts[0];
                part.1 = "F32";
                part.3 = patterned_bytes(7, "F32", part.3.len() * 2);
            });
        }
        mark_namespace(root)?;
        let view = CheckpointView::select(root, CoreView::Original)?;
        let routed = |n| {
            plan_routed_layer_staging(
                &view,
                "model.layers.0.mlp",
                2,
                n,
                false,
                false,
                ExpertTileOrder::InputMajor,
            )
        };
        let layers = [routed(0)?, routed(1)?];
        for (owners, embedding) in [(None, 0), (Some(&[0, 1][..]), 1)] {
            if encoded && embedding == 1 {
                let err = with_contract(&view, owners, embedding, |plans, contract, [a, b]| {
                    let budgets = [a.staging.bytes()?, b.staging.bytes()? - 1];
                    let layouts = plans.each_ref().map(|p| p.layout().clone());
                    push_fitq2_dense::check_group_landing(
                        &view,
                        layouts,
                        contract,
                        budgets,
                        &layers,
                        |_| unreachable!(),
                    )
                })
                .unwrap_err();
                assert!(
                    err.to_string()
                        .contains("FITQ dense host admission exceeded"),
                    "{err:#}"
                );
            }
            with_contract(&view, owners, embedding, |plans, contract, [a, b]| {
                let budgets = [a.staging.bytes()?, b.staging.bytes()?];
                let layouts = plans.each_ref().map(|p| p.layout().clone());
                use crate::shared::memory::push_fitq2::{RoutedPush, RtxSet};
                let experts = layers.each_ref().map(|layer| vec![layer.clone()]);
                let set = |n: usize| {
                    let refs = experts[n].iter().collect::<Vec<_>>();
                    let push = RoutedPush::new(&refs, 0)?;
                    RtxSet::new(
                        view.snapshot(),
                        experts[n].clone().into(),
                        push.device_bytes(),
                        push.tail_bytes(),
                        push.pinned_bytes(),
                    )
                };
                crate::shared::experts::rtx::push::tests::check_fitq2_alone(
                    &view,
                    layouts,
                    contract,
                    budgets,
                    vec![[set(0)?, set(1)?]],
                    &experts,
                    |n| {
                        let plan = &plans[n];
                        let device = Device {
                            library: &library,
                            id: 0,
                        };
                        let arena = DeviceWeightArena::new(
                            device,
                            plan.layout().clone(),
                            crate::shared::memory::TEST_ARENA,
                        )?;
                        let _mounted = load_dense(plan, device, &arena)?;
                        let mut sink = HostArenaSink::new(plan.layout().clone());
                        for (name, target) in plan.layout().views() {
                            let mut data = vec![0; target.bytes()];
                            library.copy_d2h_quiescent(
                                &mut data,
                                arena.view(name, target.bytes())?.buffer,
                            )?;
                            sink.write_view(name, 0, &data)?;
                        }
                        Ok(sink)
                    },
                    |rank, arena| {
                        let weights = group::adopt(&plans[rank], arena.allocation().device, arena)?;
                        assert_eq!(weights.exact.contains_key(EMBEDDING), rank == embedding);
                        assert_eq!(weights.head.is_some(), rank == 0);
                        Ok(())
                    },
                )
            })?;
        }
    }
    Ok(())
}
