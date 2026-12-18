//! Finite routed-prefix candidates shared by Qwen planning and loading.
use super::*;
use cuteafd_loader_placement::{placement::planner::Choice, placement::planner::Requires};
use cuteafd_loader_placement::serving_capacity::WeightArenaLayout;

#[derive(Debug, Clone)]
pub struct ExpertCandidate {
    pub layers: Vec<usize>,
    pub arenas: Vec<(usize, WeightArenaLayout)>,
    pub workspace: Vec<Allocation>,
    /// Loader fit witness, including shared mutable owners charged elsewhere.
    pub backend_bytes: Vec<u64>,
}

#[derive(Debug, Clone)]
pub struct QwenExperts {
    pub layers: Vec<usize>,
    pub destinations: Vec<u8>,
    pub candidates: Vec<ExpertCandidate>,
}

impl QwenExperts {
    pub fn read(catalog: &cuteafd_loader_placement::OfficialV41Catalog, native_lib: &std::path::Path,
        layers: usize, gpus: usize, attention: AttentionPlacement, rows: u64) -> anyhow::Result<Self> {
        Self::read_with_packages(catalog, native_lib, layers, gpus, attention, rows, true)
    }

    /// Header-only inventories remain useful before exports exist. They do not
    /// claim to have priced an executable backend, only the exchange between two
    /// GPUs; runtime always uses `read`.
    pub fn headers(catalog: &cuteafd_loader_placement::OfficialV41Catalog, layers: usize, gpus: usize,
        attention: AttentionPlacement, rows: u64) -> anyhow::Result<Self> {
        Self::read_with_packages(catalog, std::path::Path::new("/uninstalled/lib.so"), layers, gpus, attention, rows, false)
    }

    fn read_with_packages(catalog: &cuteafd_loader_placement::OfficialV41Catalog, native_lib: &std::path::Path,
        layers: usize, gpus: usize, attention: AttentionPlacement, rows: u64, installed: bool) -> anyhow::Result<Self> {
        use anyhow::{ensure, Context};
        use cuteafd_loader_placement::formats::fp8_experts::Slicing;
        use cuteafd_loader_placement::{serving_capacity::expert_weight_arena_id, serving_capacity::fp8_expert_regions};
        ensure!((1..=2).contains(&gpus) && layers > 0 && rows > 0,
            "invalid Qwen resident expert geometry");
        let root = native_lib.parent().unwrap_or(std::path::Path::new("."));
        let shape = catalog.routed_experts();
        ensure!(shape.first_layer == 0 && layers <= shape.layers, "Qwen routed prefix outside checkpoint");
        let packages = if let Some(exl3) = catalog.exl3() {
            let root = root.join("exl3").join(exl3.package_name("qwen4"));
            (0..gpus).map(|rank| root.join(if gpus == 1 { "rtx-tp1".into() }
                else { format!("rtx-tp2-rank{rank}") })).collect::<Vec<_>>()
        } else if gpus == 2 { dual_packages(catalog, native_lib)?.to_vec() }
        else {
            let tensors = catalog.fp8().context("Qwen expert headers unavailable")?;
            vec![root.join("fp8").join(tensors.format().package_name("qwen4")).join("tp1")]
        };
        let mut workspace = Vec::new();
        let mut regions = Vec::new();
        for rank in 0..gpus {
            let location = Location::coordinator(rank as u8);
            // The checkpoint half this GPU holds; a single GPU holds the whole experts.
            let half = if gpus == 2 { expert_half(attention, rank) } else { 0 };
            let prefix = format!("qwen.experts.rank{rank}");
            let mut allocations = Vec::new();
            let layer_regions = if let Some(exl3) = catalog.exl3() {
                let capacities = if installed {
                    cuteafd_core::Exl3RowPolicy::for_geometry(cuteafd_core::ExpertGeometry::QWEN4)
                        .capacities(usize::try_from(rows)?)?
                } else { Vec::new() };
                let manifests = capacities.iter().map(|capacity| -> anyhow::Result<serde_json::Value> {
                    let path = packages[half].join(format!("m{capacity}/v41_exl3.json"));
                    let raw = match std::fs::read(&path) {
                        Ok(bytes) => bytes,
                        Err(err) if err.kind() == std::io::ErrorKind::NotFound
                            && exl3.codebook() == cuteafd_loader_io::Exl3Codebook::Mul1 =>
                        {
                            let layout = packages[half].file_name().and_then(|s| s.to_str()).unwrap_or("rtx");
                            anyhow::bail!(
                                "{}",
                                exl3.codebook().missing_package_detail(
                                    "qwen4",
                                    exl3.decoder_tiers(),
                                    layout,
                                    &[root.join("exl3")],
                                )
                            );
                        }
                        Err(err) => return Err(err).with_context(|| format!("read Qwen expert package {}", path.display())),
                    };
                    let manifest: serde_json::Value = serde_json::from_slice(&raw)?;
                    exl3.codebook().check_aot_manifest(&manifest)?;
                    let width = exl3.residency(cuteafd_loader_placement::V41Exl3Layer::Backbone(0), gpus, half)?.intermediate;
                    ensure!(manifest["hidden"].as_u64() == Some(shape.hidden as u64)
                        && manifest["intermediate"].as_u64() == Some(width as u64)
                        && manifest["experts"].as_u64() == Some(shape.experts as u64)
                        && manifest["top_k"].as_u64() == Some(shape.topk as u64)
                        && manifest["capacity"].as_u64() == Some(*capacity as u64)
                        && manifest["output_dtype"].as_str() == Some("fp32"),
                        "Qwen expert package geometry mismatch: {}", path.display());
                    Ok(manifest)
                }).collect::<anyhow::Result<Vec<_>>>()?;
                if installed {
                    allocations.extend(cuteafd_loader_placement::serving_capacity::Exl3WorkspaceLayout::from_manifests(
                        &manifests, true, Exl3Epilogue::Sum)?.allocations(&prefix, location, PlanLifetime::RESIDENT));
                    allocations.push(Allocation::buffer(format!("{prefix}.output"), location,
                        rows * shape.hidden as u64 * 4, PlanLifetime::RESIDENT, Category::Experts, "expert output"));
                }
                (0..layers).map(|layer| {
                    let name = if gpus == 1 { format!("BackboneFull {{ layer: {layer} }}.0") }
                        else { format!("BackboneTp2 {{ layer: {layer}, rank: {half} }}.0") };
                    Ok(vec![(name, exl3.residency(cuteafd_loader_placement::V41Exl3Layer::Backbone(layer), gpus, half)?
                        .device_arena_layout()?.1)])
                }).collect::<anyhow::Result<Vec<_>>>()?
            } else {
                let tensors = catalog.fp8().context("Qwen native experts unavailable")?.for_coordinator();
                if installed {
                let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(
                    packages[half].parent().context("Qwen package parent")?.join("manifest.json"))?)?;
                let layout = packages[half].file_name().and_then(|name| name.to_str()).context("Qwen package layout")?;
                let scratch = cuteafd_loader_placement::placement::inventory::fp8moe_scratch_bytes(&manifest, layout, rows)?
                    .context("Qwen native expert capacity unavailable")?.max(256);
                for (name, bytes) in [("scratch", scratch), ("output", rows * shape.hidden as u64 * 2)] {
                    allocations.push(Allocation::buffer(format!("{prefix}.{name}"), location, bytes,
                        PlanLifetime::RESIDENT, Category::Experts, format!("expert {name}")));
                }
                }
                // Each layer's immutable native plane inventory is independent
                // of the selected prefix. Resolve it once, before expanding
                // the distinct candidate arena layouts and their canonical IDs.
                let slicing = if gpus == 1 { Slicing::Padded } else { Slicing::Blocks(128) };
                (0..layers).map(|layer| fp8_expert_regions(&tensors, &[layer], gpus, half, slicing))
                    .collect::<anyhow::Result<Vec<_>>>()?
            };
            regions.push(layer_regions);
            workspace.extend(allocations);
        }
        if gpus == 2 {
            // With the head split both GPUs run the router, so only their routes cross; the partials' links are step owners.
            let demands = if attention == AttentionPlacement::Heads {
                let requests = crate::families::qwen4::head_split::route_requests(shape.topk, usize::try_from(rows)?);
                let [live, checked, control, abort] = requests[..] else { unreachable!("one lane's route link") };
                (0..2).flat_map(|gpu| [("expert receive", live + checked), ("expert peer control", control), ("expert abort word", abort)]
                    .map(|(group, bytes)| Demand::new(gpu, Category::Transport, group, bytes, Basis::Formula))).collect()
            } else {
                cuteafd_loader_placement::serving_capacity::OwnerTp2Rows::new(shape.hidden as u64,
                    shape.topk as u64, rows, catalog.exl3().is_some())?.demands()?
            };
            let demands = demands.into_iter().chain(super::dual_peer_diagnostics(
                cuteafd_loader_placement::serving_capacity::peer_wait_diagnostics()));
            // The receive demand represents two independent driver requests.
            for demand in demands {
                let copies = if demand.group == "expert receive" { 2 } else { 1 };
                for index in 0..copies {
                    workspace.push(Allocation::buffer(format!("qwen.experts.{}.{}.{index}", demand.gpu, demand.group),
                        Location::coordinator(demand.gpu), demand.bytes / copies,
                        PlanLifetime::RESIDENT, demand.category, demand.group.clone()));
                }
            }
        }
        let mut candidates = Vec::new();
        for count in 0..=layers {
            let selected = (0..count).collect::<Vec<_>>();
            let arenas = if count == 0 { Vec::new() } else {
                (0..gpus).map(|rank| {
                    let selected_regions = regions[rank][..count].iter().flatten().cloned().collect::<Vec<_>>();
                    Ok((rank, WeightArenaLayout::new(expert_weight_arena_id(
                        if catalog.exl3().is_some() { "exl3" } else { "fp8" }, rank as i32, &selected_regions)?, selected_regions)?))
                }).collect::<anyhow::Result<Vec<_>>>()?
            };
            let workspace = if count == 0 {
                if gpus == 2 { Self::terminal_owners() } else { Vec::new() }
            } else { workspace.clone() };
            let backend_bytes = (0..gpus).map(|rank| {
                arenas.iter().filter(|(owner, _)| *owner == rank).map(|(_, arena)| arena.bytes() as u64).sum::<u64>()
                    + workspace.iter().filter(|allocation| allocation.view.is_none()
                        && allocation.location == Location::coordinator(rank as u8)
                        && allocation.id.starts_with("qwen.experts.rank")).map(|allocation| allocation.bytes).sum::<u64>()
            }).collect();
            candidates.push(ExpertCandidate { layers: selected, arenas, workspace, backend_bytes });
        }
        Ok(Self { layers: (0..layers).collect(), destinations: (0..gpus as u8).collect(), candidates })
    }

    /// Share the mutable TP1 scratch/output with the independently backed MTP
    /// weight set. Each binding keeps only its private counters/LUT/wire owners.
    pub fn serial_draft(&mut self, catalog: &cuteafd_loader_placement::OfficialV41Catalog, device: i32)
        -> anyhow::Result<(WeightArenaLayout, Vec<Demand>)> {
        use anyhow::{ensure, Context};
        ensure!(self.destinations == [0], "Qwen serial draft requires one whole owner");
        let exl3 = catalog.exl3().context("Qwen serial draft requires EXL3")?;
        let template = self.candidates.last().context("Qwen expert candidates missing")?.workspace.clone();
        let mut fixed = Vec::new();
        for allocation in template.iter().filter(|allocation| allocation.view.is_none()) {
            let shared = allocation.id.contains(".shared.") || allocation.id.ends_with(".output");
            fixed.push(Demand::new(0, allocation.category,
                if shared { format!("serial EXL3 {}", allocation.id) }
                else { format!("MTP EXL3 {}", allocation.id) }, allocation.bytes, Basis::Exact));
        }
        for candidate in &mut self.candidates {
            candidate.workspace.retain(|allocation| !allocation.id.contains(".shared.")
                && !allocation.id.ends_with(".output")
                && allocation.view.as_ref().is_none_or(|view| !view.backing.contains(".shared.")));
        }
        let bytes = exl3.residency(cuteafd_loader_placement::V41Exl3Layer::Dspark(0), 1, 0)?.device_arena_layout()?.1;
        let regions = vec![("Dspark { stage: 0 }.0".to_string(), bytes)];
        let arena = WeightArenaLayout::new(cuteafd_loader_placement::serving_capacity::expert_weight_arena_id("exl3", device, &regions)?, regions)?;
        Ok((arena, fixed))
    }

    /// Minimal existing PeerExchange: one 256-byte receive/control/abort request
    /// per rank, retained as the residual hop terminal owner without RTX experts.
    pub fn terminal_owners() -> Vec<Allocation> {
        (0..2).flat_map(|rank| ["receive", "control", "abort"].into_iter()
            .chain(cuteafd_loader_placement::serving_capacity::peer_wait_diagnostics().then_some("progress"))
            .map(move |name| Allocation::buffer(format!("qwen.terminal.{rank}.{name}"), Location::coordinator(rank),
                256, PlanLifetime::RESIDENT, Category::Transport, "Qwen terminal exchange"))).collect()
    }

    pub fn pin(onboard: Onboard) -> Pin<u64> {
        match onboard { Onboard::Auto => Pin::Auto, Onboard::Layers(count) => Pin::Exact(count as u64) }
    }

    pub fn extend(&self, variables: &mut Vec<Variable>,
        components: &mut Vec<Component>, maximum: u64) -> Result<(), Refusal> {
        if self.layers.is_empty() || self.candidates.is_empty()
            || self.candidates.iter().any(|candidate| candidate.layers.len() > self.layers.len()
                || candidate.layers != self.layers[..candidate.layers.len()])
            || self.candidates.windows(2).any(|pair| pair[0].layers.len() >= pair[1].layers.len()) {
            return Err(Refusal::InvalidFact("invalid Qwen routed prefix candidates".into()));
        }
        let variable = variables.len();
        variables.push(Variable::Onboard { layers: self.layers.clone(), destination: self.destinations.clone(),
            counts: self.candidates.iter().map(|candidate| candidate.layers.len()).collect() });
        let first_component = components.len();
        for (option, candidate) in self.candidates.iter().enumerate() {
            for (rank, layout) in &candidate.arenas {
                for mut component in weight_arena_components(layout, Location::coordinator(*rank as u8),
                    PlanLifetime::RESIDENT, maximum, cuteafd_core::memory_layout::MemoryKind::Experts)? {
                    component.activation = Activation::choice(variable, option);
                    components.push(component);
                }
            }
            for allocation in &candidate.workspace {
                let mut component = Component::allocation(allocation.clone(),
                    ByteCurve::fixed(allocation.bytes, maximum), false, maximum);
                component.activation = Activation::choice(variable, option);
                components.push(component);
            }
        }
        let mut owners = components.split_off(first_component);
        cuteafd_loader_placement::placement::planner::fixed_request_tails(&mut owners, maximum, &[])?;
        components.extend(owners);
        Ok(())
    }

    /// Enforce Spark/local ownership invariants shared by planner and engine:
    /// zero Sparks require all routed layers on RTX; multi-wave prefill (`> 1`)
    /// requires at least one routed layer to remain on Sparks.
    pub fn requirements(&self, sparks: usize, prefill_waves: u64, variable: usize) -> Vec<Requires> {
        self.candidates.iter().enumerate().filter(|(_, candidate)|
            (sparks == 0 && candidate.layers.len() != self.layers.len())
                || (sparks > 0 && prefill_waves > 1 && candidate.layers.len() == self.layers.len()))
            .map(|(option, _)| Requires { when: Choice { variable, option }, any_of: vec![] })
            .collect()
    }

    pub fn remap_devices(&mut self, devices: &[i32]) -> anyhow::Result<()> {
        use anyhow::ensure;
        ensure!(devices.len() == self.destinations.len(), "Qwen expert device map differs from owners");
        for candidate in &mut self.candidates {
            for (rank, arena) in &mut candidate.arenas {
                let regions = arena.views().iter().map(|(name, view)| (name.clone(), view.bytes())).collect::<Vec<_>>();
                // Preserve the declared order, not the BTreeMap's lexical order.
                let mut regions = regions;
                regions.sort_by_key(|(name, _)| arena.view(name).unwrap().offset());
                let format = if regions[0].0.starts_with("Backbone") { "exl3" } else { "fp8" };
                *arena = WeightArenaLayout::new(cuteafd_loader_placement::serving_capacity::expert_weight_arena_id(
                    format, devices[*rank], &regions)?, regions)?;
            }
        }
        Ok(())
    }

    pub fn selected(&self, layers: &[usize]) -> Result<&ExpertCandidate, Refusal> {
        self.candidates.iter().find(|candidate| candidate.layers == layers)
            .ok_or_else(|| Refusal::InvalidFact("Qwen admitted an undeclared routed prefix".into()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_placement::formats::fp8_experts::Slicing;
    use crate::{plan::testing::nvfp4, plan::testing::qwen4_config, plan::testing::write_snapshot};
    use cuteafd_loader_placement::{serving_capacity::expert_weight_arena_id, serving_capacity::fp8_expert_regions};

    #[test]
    fn native_prefixes_match_individually_resolved_arenas() -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        let layers = 4;
        let mut config = qwen4_config(layers);
        config["quantization_config"] = serde_json::json!({"quant_method": "modelopt", "quant_algo": "NVFP4",
            "config_groups": {"group_0": {"weights": {"num_bits": 4, "type": "float", "group_size": 16}}}});
        let mut tensors = Vec::new();
        for layer in 0..layers {
            for expert in 0..512 {
                for (projection, n, k) in [("gate_proj", 640, 2560), ("up_proj", 640, 2560), ("down_proj", 2560, 640)] {
                    tensors.extend(nvfp4(&format!("model.language_model.layers.{layer}.mlp.experts.{expert}.{projection}"), n, k));
                }
            }
        }
        write_snapshot(root.path(), &config, &tensors, None);
        let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(root.path(), crate::FAMILIES)?;
        let tensors = catalog.fp8().unwrap().for_coordinator();
        for gpus in 1..=2 {
            let experts = QwenExperts::headers(&catalog, layers, gpus, AttentionPlacement::Layers, 64)?;
            assert_eq!(experts.candidates.len(), layers + 1);
            assert!(experts.candidates[0].arenas.is_empty());
            for count in 1..=layers {
                let candidate = &experts.candidates[count];
                assert_eq!(candidate.arenas.len(), gpus);
                assert_eq!(candidate.layers, (0..count).collect::<Vec<_>>());
                let slicing = if gpus == 1 { Slicing::Padded } else { Slicing::Blocks(128) };
                for rank in 0..gpus {
                    // The old path resolved each candidate independently.
                    let regions = fp8_expert_regions(&tensors, &candidate.layers, gpus, rank, slicing)?;
                    let expected = WeightArenaLayout::new(expert_weight_arena_id("fp8", rank as i32, &regions)?, regions)?;
                    assert_eq!(candidate.arenas[rank], (rank, expected));
                    assert_eq!(candidate.backend_bytes[rank], candidate.arenas[rank].1.bytes() as u64);
                }
            }
        }
        Ok(())
    }
}
