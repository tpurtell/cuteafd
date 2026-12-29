//! Isolate the process-wide coordinator registration from other planner tests.
use anyhow::Result;
use cuteafd_core::{memory_layout::Category, memory_policy::MemoryPolicy};
use cuteafd_daemon_shared::shared::memory_report::reconcile::{
    install_static_sidecar_graph_growth, record_sidecar_owners, SidecarOwnerAccounting,
};
use cuteafd_loader_placement::placement::{planner as p, reserve, sampled_baseline as baseline};

const MIB: u64 = 1 << 20;

struct Prepared(p::Contract);
impl p::Recipe for Prepared {
    fn prepare(&self, _: &p::Request) -> Result<p::Contract, p::Refusal> {
        Ok(self.0.clone())
    }
}

#[test]
fn primary_reserves_only_unresident_static_graphs_on_each_launch_rank() -> Result<()> {
    let register = |device, name: &str, capacity, resident| {
        record_sidecar_owners(SidecarOwnerAccounting {
            device,
            sidecar: name.into(),
            weights_bytes: MIB,
            graphs_bytes: capacity,
            graphs_resident_bytes: Some((resident, capacity)),
            pre_primary_baseline_bytes: MIB + resident,
            ..Default::default()
        })
    };
    // #1582 prewarm level and ON capacity. The high-water mark is not a credit.
    let _partial = register(7, "partial", 126 * MIB, 16 * MIB)?;
    let _cold = register(2, "cold", 90 * MIB, 0)?;
    let _another = register(2, "second", 16 * MIB, 0)?;
    let _full = register(2, "full", 8 * MIB, 8 * MIB)?;
    let _other = register(0, "unrelated", 64 * MIB, 0)?;
    let _elastic = record_sidecar_owners(SidecarOwnerAccounting {
        device: 7,
        sidecar: "elastic".into(),
        elastic_vmm: true,
        graphs_bytes: 32 * MIB,
        static_graph_and_const_bytes: 32 * MIB,
        ..Default::default()
    })?;
    install_static_sidecar_graph_growth(&[7, 2])?;
    install_static_sidecar_graph_growth(&[7, 2])?;
    assert!(install_static_sidecar_graph_growth(&[2, 7]).is_err());

    // 64 MiB sampled, 128 MiB left under the logical cap before padding,
    // sidecar growth and primary KV (one MiB per page on each rank).
    let total = 512 * MIB;
    let free = total - 64 * MIB;
    let mut budgets = Vec::new();
    let mut contract = p::Contract::fixed(
        64,
        128,
        2,
        p::Facts {
            phase_order: p::PhaseOrder::TARGET_THEN_DRAFT,
            allocations: vec![],
            resident_weights: vec![],
            deferred: vec![],
            sequential: vec![],
            reservations: vec![],
            allowances: vec![],
            driver_page_tables: vec![],
            allocation_granularity: vec![],
        },
    );
    contract.variables = vec![
        p::Variable::Prefill(vec![p::PrefillShape { rows: 64, waves: 1 }]),
        p::Variable::Lanes(vec![1]),
    ];
    for rank in 0..2 {
        let location = p::Location::coordinator(rank);
        budgets.push(p::Budget {
            id: format!("rtx{rank}"),
            locations: vec![location],
            physical_bytes: total,
            logical_bytes: 192 * MIB,
            headroom: 8 * MIB,
            baseline: p::Baseline::Sampled {
                free,
                phase: p::Phase::Load,
                source: "preweight".into(),
            },
        });
        let mut kv = p::Component::allocation(
            p::Allocation::buffer(
                format!("kv{rank}"),
                location,
                MIB,
                p::Lifetime::TARGET,
                Category::Kv,
                "kv",
            ),
            p::ByteCurve::fixed(MIB, 128),
            false,
            128,
        );
        kv.byte_extent(p::ByteCurve::linear(MIB, MIB, 128))?;
        contract.components.push(kv);
    }
    baseline::charge_once(&mut budgets, &mut contract, "primary")?;
    let request = p::Request {
        context: 64.into(),
        pool: p::Pin::Auto,
        onboard: p::Pin::Auto,
        prefill: p::Pin::Auto,
        spark_reply_formats: Default::default(),
        operation: p::Operation::Serving,
        resident_weight_limit: None,
    };
    let recipe = Prepared(contract);
    for (gpu_reserve, pages) in [(None, 10u64), (Some(0), 18), (Some(3 * MIB), 15)] {
        let policy = MemoryPolicy {
            memory_padding: Some(8 * MIB),
            gpu_reserve,
            ..Default::default()
        };
        let plan = policy.scoped(|| p::solve(request.clone(), budgets.clone(), &recipe))?;
        assert_eq!(plan.pool_tokens, pages * 64);
        assert_eq!(plan.remaining("rtx0", p::Phase::Growth), Some(0));
        assert_eq!(plan.remaining("rtx1", p::Phase::Growth), Some(4 * MIB));
        for (rank, growth) in [(0, 110 * MIB), (1, 106 * MIB)] {
            let location = p::Location::coordinator(rank);
            assert!(baseline::charged_once(&plan, location, total, free));
            let items = plan.items_at(location, p::Phase::Growth)?;
            let owners = policy.scoped(|| {
                reserve::breakdown(
                    format!("rtx{rank}"),
                    cuteafd_core::memory_policy::DeviceKind::Gpu,
                    192 * MIB,
                    plan.budgets[rank as usize].headroom,
                    &items,
                )
            });
            assert_eq!(owners.other_bytes, 0);
            assert!(owners.kv_bytes + owners.reserve_bytes() <= owners.cap_bytes);
            assert_eq!(
                owners
                    .reserve
                    .iter()
                    .filter(|o| o.name == baseline::SIDECAR_GRAPH_GROWTH)
                    .map(|o| o.bytes)
                    .collect::<Vec<_>>(),
                [growth]
            );
            let inline = baseline::items(rank as usize, total - free, "preweight");
            assert_eq!(
                inline.map(|item| item.bytes).collect::<Vec<_>>(),
                [total - free, growth]
            );
        }
        let mut pinned = request.clone();
        pinned.pool = p::Pin::Exact(plan.pool_tokens + 64);
        assert!(policy.scoped(|| p::solve(pinned, budgets.clone(), &recipe)).is_err());
    }
    Ok(())
}
