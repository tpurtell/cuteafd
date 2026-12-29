//! Packed still-tower owner choices for the existing joint admission solver.
use cuteafd_loader_placement::media::still_tower::StillTowerInventory;
use crate::{plan::MediaMode, plan::encoder, plan::encoder::EncoderHardware, plan::encoder::EncoderPlacement, plan::encoder::EncoderKind, plan::encoder::EncoderRequest};
use cuteafd_loader_placement::placement::planner::*;
use cuteafd_core::memory_layout::Category;

#[derive(Clone,Debug)]
pub struct StillEncoder {
    pub inventory: StillTowerInventory,
    pub candidates: Vec<EncoderPlacement>,
    pub media_cache: u64,
    /// Host memory that loading an RTX tower takes beyond the target's own load staging.
    pub load_host: u64,
    /// Whether an RTX-placed tower decodes `Bf16Rows` on the coordinator host through the mount.
    /// `true` for mounted checkpoints; set `false` when RTX weights arrive by SparkNest push
    /// (whose host staging is charged separately). Remote Spark vision replicas always decode
    /// from their own mounted snapshot and keep their Spark-side `inventory.decoded_host_bytes`
    /// charge independently of this flag.
    pub rtx_mount_decode: bool,
}
impl StillEncoder {
    pub fn planned(checkpoint: &cuteafd_loader_placement::plan::Checkpoint, mode: MediaMode,
        replicas: usize, budgets: &[Budget], media_cache: u64) -> anyhow::Result<Option<Self>> {
        if mode == MediaMode::Off
            || (checkpoint.config.get("vision_config").is_none()
                && checkpoint.config.get("vision_encoder").is_none())
        {
            return Ok(None);
        }
        let rows = match checkpoint.model_type() {
            Some("kimi_k3" | "kimi_k31") => cuteafd_loader_io::media::vision_contracts::kimi::MAX_IMAGE_TOKENS as usize,
            Some("minimax_m3_vl") => cuteafd_loader_io::media::vision_contracts::minimax::MAX_IMAGE_TOKENS,
            Some("inkling2" | "inkling2_loop" | "step5_vl") => 4096,
            Some("glm_loop") => cuteafd_loader_io::media::GLM54_MAX_IMAGE_TOKENS,
            Some("hy_v4_flash") => cuteafd_loader_io::media::vision_contracts::hy4_flash::MAX_MERGED_ROWS,
            Some("hy_v4_vl") => cuteafd_loader_io::media::vision_contracts::hy4::MAX_MERGED_ROWS,
            None if checkpoint.config.get("vision_encoder").is_some() => {
                cuteafd_loader_io::media::vision_contracts::pixtral::NemoChonkPixtralContract::from_params(
                    &checkpoint.config,
                )?
                .max_merged_tokens()
            }
            _ => anyhow::bail!("unsupported independent still tower"),
        };
        let inventory = StillTowerInventory::from_checkpoint(checkpoint, rows)?;
        let mut hardware = EncoderHardware { v41: false, gpus: Vec::new(), sparks: Vec::new() };
        for budget in budgets {
            for location in &budget.locations {
                match *location {
                    Location { device: Device::Coordinator(rank), domain: Domain::Device } => {
                        if usize::from(rank) != hardware.gpus.len() {
                            anyhow::bail!("still encoder coordinator budgets are not rank ordered");
                        }
                        hardware.gpus.push(encoder::EncoderGpuBudget { free_bytes: budget.available()?, kv_target_bytes: 0 });
                    }
                    Location { device: Device::Spark(rank), domain: Domain::Managed } => {
                        hardware.sparks.push(encoder::EncoderSparkBudget { rank: usize::from(rank),
                            host: format!("spark{rank}"), idle: false, expert_bytes: 0, free_bytes: budget.available()? });
                    }
                    _ => {}
                }
            }
        }
        Ok(Some(Self::new(inventory, mode, replicas, &hardware, media_cache)?))
    }

    pub fn new(inventory: StillTowerInventory, mode: MediaMode, replicas: usize,
        hardware: &EncoderHardware, media_cache: u64) -> Result<Self,Refusal> {
        let request=EncoderRequest {mode,weights:inventory.arena.bytes() as u64,
            scratch:inventory.scratch,copies:replicas};
        let mut candidates=encoder::candidates(&request,hardware);
        if mode==MediaMode::Auto && request.weights>0 {
            candidates.push(encoder::encoder_placement(MediaMode::Off,hardware,0,0,1));
        }
        if candidates.is_empty() {return Err(Refusal::InvalidFact("still encoder has no candidate device".into()));}
        Ok(Self {inventory,candidates,media_cache,load_host:0,rtx_mount_decode:true})
    }

    /// Append one encoder variable. Each candidate charges a single packed
    /// backing plus scratch; views never become independent allocations.
    pub fn extend(&self,variables:&mut Vec<Variable>,components:&mut Vec<Component>,maximum:u64)
        -> Result<(),Refusal> {
        let variable=variables.len();
        variables.push(Variable::Encoder(encoder::solver_options(self.candidates.iter().map(|tower| [tower]))));
        let mut spark_blas = Vec::new();
        for (option,placement) in self.candidates.iter().enumerate() {
            let locations=match placement.kind {
                EncoderKind::Off=>Vec::new(),
                EncoderKind::Rtx {gpu}=>vec![Location::coordinator(u8::try_from(gpu)
                    .map_err(|_| Refusal::Overflow("encoder GPU rank"))?)],
                EncoderKind::Spark {..}=>placement.spark_ranks().into_iter().map(|rank|
                    u8::try_from(rank).map(|rank|Location {device:Device::Spark(rank),domain:Domain::Managed})
                        .map_err(|_|Refusal::Overflow("encoder Spark rank"))).collect::<Result<Vec<_>,_>>()?,
                EncoderKind::SparkIdle {..}=>return Err(Refusal::InvalidFact("idle external still encoder has no admitted budget".into())),
            };
            let mut owners=Vec::new();
            for (copy,location) in locations.into_iter().enumerate() {
                let backing=format!("{}.candidate{option}.copy{copy}",self.inventory.arena.id());
                let bytes=self.inventory.arena.bytes() as u64;
                let root=Allocation::buffer(&backing,location,bytes,Lifetime::RESIDENT,Category::Weights,cuteafd_loader_placement::media::still_tower::vision_weight_arena_label());
                owners.push(Component::allocation(root.clone(),ByteCurve::fixed(bytes,maximum),false,maximum));
                for (name, view) in self.inventory.arena.views() {
                    let mut alias = Allocation::buffer(format!("{backing}.{name}"), location,
                        view.bytes() as u64, Lifetime::RESIDENT, Category::Weights, "vision tensor view");
                    alias.view = Some(View { backing: backing.clone(), offset: view.offset() as u64 });
                    owners.push(Component::allocation(alias, ByteCurve::fixed(view.bytes() as u64, maximum), false, maximum));
                }
                if matches!(location.device,Device::Coordinator(_)) {
                    owners.push(Component::resident_weight(ResidentWeight::from_allocation(&root,
                        cuteafd_loader_placement::placement::ResidentWeights(bytes)),ByteCurve::fixed(bytes,maximum)));
                    if let Some(tail)=exact_owner_tail(format!("{backing}.tail"),backing.clone(),location,
                        Lifetime::RESIDENT,vec![bytes],maximum)? {owners.push(tail);}
                } else if matches!(location.device,Device::Spark(_)) && bytes>0 {
                    owners.push(Component {
                        activation: Activation::always(),
                        bytes: ByteCurve::fixed(bytes, maximum),
                        kind: ComponentKind::DriverPageTables {
                            model: DriverPageTableModel::Sm121Arena,
                            location,
                            lifetime: Lifetime::RESIDENT,
                            backing: backing.clone(),
                        },
                    });
                }
                let scratch_id=format!("{backing}.scratch");
                let scratch=Allocation::buffer(scratch_id.clone(),location,self.inventory.scratch,
                    Lifetime::RESIDENT,Category::Workspace,"vision scratch");
                owners.push(Component::allocation(scratch,ByteCurve::fixed(self.inventory.scratch,maximum),false,maximum));
                if matches!(location.device,Device::Coordinator(_)) {
                    if let Some(tail)=exact_owner_tail(format!("{backing}.scratch.tail"),scratch_id,location,
                        Lifetime::RESIDENT,vec![self.inventory.scratch],maximum)? {owners.push(tail);}
                } else if let Device::Spark(rank)=location.device {
                    if self.inventory.scratch>0 {
                        owners.push(Component {
                            activation: Activation::always(),
                            bytes: ByteCurve::fixed(self.inventory.scratch, maximum),
                            kind: ComponentKind::DriverPageTables {
                                model: DriverPageTableModel::Sm121Arena,
                                location,
                                lifetime: Lifetime::RESIDENT,
                                backing: scratch_id,
                            },
                        });
                    }
                    if self.inventory.kind.uses_blas() {
                        spark_blas.push(serving::BlasOwners {
                            name: format!("{} vision {option}/worker{rank}", self.inventory.kind.worker_prefix()),
                            process: format!("{}-media-worker-{rank}", self.inventory.kind.worker_prefix()),
                            thread: "shared/blas/media".into(),
                            location,
                            gemm: true,
                            lt: false,
                            lifetime: Lifetime::RESIDENT,
                            activation: Activation::choice(variable, option),
                        });
                    }
                }
                if matches!(location.device,Device::Spark(_)) && self.inventory.decoded_host_bytes>0 {
                    // Remote Spark vision workers run `TowerSpec::from_view` and decode `fq6`
                    // weights on that Spark's unified memory, not on the coordinator host.
                    let decode_bytes=self.inventory.decoded_host_bytes;
                    owners.push(Component::allocation(Allocation::buffer(format!("{backing}.decode"),location,decode_bytes,
                        Lifetime {first:Phase::Load,last:Phase::Load},Category::Staging,"vision Bf16Rows host decode"),
                        ByteCurve::fixed(decode_bytes,maximum),false,maximum));
                }
            }
            if placement.kind!=EncoderKind::Off && self.media_cache>0 {
                owners.push(Component::allocation(Allocation::buffer(format!("{}.media.{option}",self.inventory.arena.id()),
                    Location::HOST,self.media_cache,Lifetime::TARGET,Category::Embedding,"media/embedding-cache"),
                    ByteCurve::fixed(self.media_cache,maximum),false,maximum));
            }
            if self.rtx_mount_decode && matches!(placement.kind,EncoderKind::Rtx {..}) && self.inventory.decoded_host_bytes>0 {
                let decode_bytes=self.inventory.decoded_host_bytes;
                owners.push(Component::allocation(Allocation::buffer(format!("{}.decode.{option}",self.inventory.arena.id()),
                    Location::HOST,decode_bytes,Lifetime {first:Phase::Load,last:Phase::Load},Category::Staging,"vision Bf16Rows host decode"),
                    ByteCurve::fixed(decode_bytes,maximum),false,maximum));
            }
            if matches!(placement.kind,EncoderKind::Rtx {..}) && self.load_host>0 {
                owners.push(Component::allocation(Allocation::buffer(format!("{}.push.{option}",self.inventory.arena.id()),
                    Location::PINNED,self.load_host,Lifetime {first:Phase::Load,last:Phase::Load},Category::Staging,"vision push staging"),
                    ByteCurve::fixed(self.load_host,maximum),false,maximum));
            }
            for mut owner in owners {owner.activation=Activation::choice(variable,option);components.push(owner);}
        }
        if !spark_blas.is_empty() {
            components.extend(serving::blas_components(
                "sm_121",
                &spark_blas,
                maximum,
                PhaseOrder::TARGET_THEN_DRAFT,
            )?);
        }
        Ok(())
    }

    pub fn require_spark_worker(&self, variables: &[Variable], requires: &mut Vec<Requires>) {
        require_spark_worker_for(&self.candidates, variables, requires);
    }
    pub fn admitted(&self,solved:&ResolvedPlan)->Option<EncoderPlacement> {
        solved.decisions.encoder.and_then(|index|self.candidates.get(index).cloned())
    }
}

/// Shared retained-worker rule for every Spark encoder candidate: a Spark tower
/// option requires an active expert worker on each physical rank it names.
/// When `Variable::Onboard` is present, at least one layer must remain offboarded
/// (`count < layers.len()`). When `Variable::ExpertHome` is present, `rank` must
/// belong to its selected rank set. When neither exists, every Spark option is
/// infeasible (no vision-only idle Spark admission).
pub fn require_spark_worker_for(
    candidates: &[EncoderPlacement],
    variables: &[Variable],
    requires: &mut Vec<Requires>,
) {
    let Some(encoder) = variables.iter().position(|v| matches!(v, Variable::Encoder(_))) else { return; };
    let has_onboard = variables.iter().any(|domain| matches!(domain, Variable::Onboard { .. }));
    let has_expert_home = variables.iter().any(|domain| matches!(domain, Variable::ExpertHome { .. }));
    for (option, placement) in candidates.iter().enumerate() {
        for rank in placement.spark_ranks() {
            if has_onboard {
                let mut retained = Vec::new();
                // Families here have one ordered onboarding prefix shared by every Spark.
                for (variable, domain) in variables.iter().enumerate() {
                    if let Variable::Onboard { layers, counts, .. } = domain {
                        retained.extend(
                            counts
                                .iter()
                                .enumerate()
                                .filter(|(_, count)| **count < layers.len())
                                .map(|(opt, _)| Choice { variable, option: opt }),
                        );
                    }
                }
                requires.push(Requires { when: Choice { variable: encoder, option }, any_of: retained });
            }
            if has_expert_home {
                let mut rank_ok = Vec::new();
                for (variable, domain) in variables.iter().enumerate() {
                    if let Variable::ExpertHome { layers, rank_sets } = domain {
                        if !layers.is_empty() {
                            rank_ok.extend(
                                rank_sets
                                    .iter()
                                    .enumerate()
                                    .filter(|(_, ranks)| ranks.contains(&(rank as u8)))
                                    .map(|(opt, _)| Choice { variable, option: opt }),
                            );
                        }
                    }
                }
                requires.push(Requires { when: Choice { variable: encoder, option }, any_of: rank_ok });
            }
            if !has_onboard && !has_expert_home {
                requires.push(Requires { when: Choice { variable: encoder, option }, any_of: Vec::new() });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_placement::media::still_tower::StillTowerKind;
    use cuteafd_loader_placement::serving_capacity::WeightArenaLayout;
    fn inventory(kind:StillTowerKind)->StillTowerInventory {
        StillTowerInventory {kind,arena:WeightArenaLayout::new("vision/fixture",[("matrix".into(),4<<20),("rotary".into(),128)]).unwrap(),scratch:1<<20,max_output_rows:16698,decoded_host_bytes:0}
    }
    #[test]
    fn both_families_use_shared_spark_first_and_rtx_fallback_with_one_arena() {
        use crate::{plan::encoder::EncoderGpuBudget, plan::encoder::EncoderSparkBudget};
        for kind in [StillTowerKind::Kimi,StillTowerKind::Hy4Flash,StillTowerKind::MiniMax,StillTowerKind::Inkling2,StillTowerKind::Step5] {
            for spark_free in [u64::MAX,0] {
                let hardware=EncoderHardware {v41:false,gpus:vec![EncoderGpuBudget {free_bytes:u64::MAX,kv_target_bytes:0}],
                    sparks:vec![EncoderSparkBudget {rank:0,host:"fixture".into(),idle:false,expert_bytes:0,free_bytes:spark_free}]};
                let plan=StillEncoder::new(inventory(kind),MediaMode::Auto,1,&hardware,0).unwrap();
                assert_eq!(plan.candidates[0].kind,if spark_free>0 {EncoderKind::Spark {rank:0}} else {EncoderKind::Rtx {gpu:0}});
                let mut components=Vec::new();let mut variables=Vec::new();plan.extend(&mut variables,&mut components,16).unwrap();
                // Native generic towers (including Kimi and Hy4-flash) have
                // zero blas_workspace and never borrow the media handle.
                assert!(!components.iter().any(|c| match &c.kind {
                    ComponentKind::Allowance(a) | ComponentKind::PhysicalAllowance(a) => a.source.starts_with(serving::CUBLAS_HANDLE_OWNER),
                    ComponentKind::Allocation { template, .. } => serving::is_blas_occupancy(template),
                    _ => false,
                }), "{kind:?}");
                for option in 0..plan.candidates.len() {
                    let roots=components.iter().filter_map(|c| match &c.kind {ComponentKind::Allocation {template,..}
                        if template.id.ends_with(&format!("candidate{option}.copy0"))=>Some(template),_=>None}).collect::<Vec<_>>();
                    assert_eq!(roots.len(),usize::from(plan.candidates[option].kind!=EncoderKind::Off));
                }
            }
        }
    }
    /// Only a tower on a card is pushed by the coordinator, so only that choice takes the host memory of the push.
    #[test]
    fn loading_an_rtx_tower_takes_its_host_staging() {
        use crate::{plan::encoder::EncoderGpuBudget, plan::encoder::EncoderSparkBudget};
        let hardware=EncoderHardware {v41:false,gpus:vec![EncoderGpuBudget {free_bytes:u64::MAX,kv_target_bytes:0}],
            sparks:vec![EncoderSparkBudget {rank:0,host:"fixture".into(),idle:false,expert_bytes:0,free_bytes:u64::MAX}]};
        let mut tower=StillEncoder::new(inventory(StillTowerKind::Hy4Flash),MediaMode::Auto,1,&hardware,0).unwrap();
        for load_host in [0,128<<20] {
            tower.load_host=load_host;
            let (mut variables,mut components)=(Vec::new(),Vec::new());
            tower.extend(&mut variables,&mut components,16).unwrap();
            let charged=components.iter().filter_map(|c| match &c.kind {
                ComponentKind::Allocation {template,..} if template.location==Location::PINNED=>Some((c.activation.clone(),template.bytes,template.lifetime)),
                _=>None}).collect::<Vec<_>>();
            let expected=tower.candidates.iter().enumerate().filter(|(_,p)|load_host>0 && matches!(p.kind,EncoderKind::Rtx {..}))
                .map(|(option,_)|(Activation::choice(0,option),load_host,Lifetime {first:Phase::Load,last:Phase::Load})).collect::<Vec<_>>();
            assert_eq!((charged.len(),charged),(usize::from(load_host>0),expected));
        }
    }
    #[test]
    fn auto_towers_and_explicit_off_share_the_same_family_independent_candidates() {
        use crate::plan::encoder::EncoderGpuBudget;
        let hardware = EncoderHardware { v41: false,
            gpus: vec![EncoderGpuBudget { free_bytes: 96 << 30, kv_target_bytes: 0 }], sparks: vec![] };
        for kind in [StillTowerKind::Inkling2, StillTowerKind::MiniMax] {
            let auto = StillEncoder::new(inventory(kind), MediaMode::Auto, 1, &hardware, 0).unwrap();
            assert_eq!(auto.candidates[0].kind, EncoderKind::Rtx { gpu: 0 });
            let off = StillEncoder::new(inventory(kind), MediaMode::Off, 1, &hardware, 0).unwrap();
            assert_eq!(off.candidates.len(), 1);
            assert_eq!(off.candidates[0].kind, EncoderKind::Off);
            assert!(off.candidates[0].reason.contains("disabled"));
        }
        let absent = encoder::encoder_placement(MediaMode::Auto, &hardware, 0, 0, 1);
        assert_eq!(absent.kind, EncoderKind::Off);
        assert!(absent.reason.contains("no checkpoint tower"));
    }

    #[test]
    fn joint_solve_retries_rtx_when_spark_experts_leave_no_tower_room() {
        use crate::{plan::encoder::EncoderGpuBudget, plan::encoder::EncoderSparkBudget};
        struct Prepared(Contract);
        impl Recipe for Prepared {
            fn prepare(&self, _: &Request) -> Result<Contract, Refusal> { Ok(self.0.clone()) }
        }
        for kind in [StillTowerKind::Kimi, StillTowerKind::MiniMax, StillTowerKind::Inkling2, StillTowerKind::Step5] {
            let hardware = EncoderHardware { v41: false,
                gpus: vec![EncoderGpuBudget { free_bytes: 64 << 20, kv_target_bytes: 0 }],
                sparks: vec![EncoderSparkBudget { rank: 0, host: "fixture".into(), idle: false,
                    expert_bytes: 0, free_bytes: 64 << 20 }] };
            let encoder = StillEncoder::new(inventory(kind), MediaMode::Auto, 1, &hardware, 0).unwrap();
            for expert_bytes in [1 << 20, 60 << 20] {
                let location = Location { device: Device::Spark(0), domain: Domain::Managed };
                let mut contract = Contract::fixed(64, 1, 1, Facts { phase_order: PhaseOrder::TARGET_THEN_DRAFT,
                    allocations: vec![Allocation::buffer("experts", location, expert_bytes,
                        Lifetime::RESIDENT, Category::Experts, "routed experts")],
                    deferred: vec![], sequential: vec![], reservations: vec![], allowances: vec![],
                    resident_weights: vec![], allocation_granularity: vec![], driver_page_tables: vec![] });
                contract.variables.extend([Variable::Prefill(vec![PrefillShape { rows: 64, waves: 1 }]),
                    Variable::Lanes(vec![1])]);
                contract.variables.push(Variable::ExpertHome { layers: vec![0], rank_sets: vec![vec![0]] });
                encoder.extend(&mut contract.variables, &mut contract.components, 1).unwrap();
                encoder.require_spark_worker(&contract.variables, &mut contract.requires);
                let budgets = [Location::coordinator(0), location].into_iter().enumerate().map(|(i, location)|
                    Budget { id: format!("device{i}"), locations: vec![location], physical_bytes: 64 << 20,
                        logical_bytes: 64 << 20, headroom: 0,
                        baseline: Baseline::Forecast { occupied: 0, source: "test".into(), assumed: false } }).collect();
                let solved = solve(Request { context: 64.into(), pool: Pin::Exact(64), onboard: Pin::Auto,
                    prefill: Pin::Auto, operation: Operation::Serving, resident_weight_limit: None,
                    spark_reply_formats: Default::default() }, budgets, &Prepared(contract)).unwrap();
                let expected = if expert_bytes == 1 << 20 { EncoderKind::Spark { rank: 0 } }
                    else { EncoderKind::Rtx { gpu: 0 } };
                assert_eq!(encoder.admitted(&solved).unwrap().kind, expected);
                let roots = solved.facts.allocations.iter().filter(|a| a.group == cuteafd_loader_placement::media::still_tower::vision_weight_arena_label())
                    .collect::<Vec<_>>();
                assert_eq!(roots.len(), 1);
                assert_eq!(roots[0].bytes, encoder.inventory.arena.bytes() as u64);
                let aliases = solved.facts.allocations.iter().filter(|a| a.view.as_ref()
                    .is_some_and(|v| v.backing == roots[0].id)).count();
                assert_eq!(aliases, encoder.inventory.arena.views().len());
                let tails = solved.facts.allocation_granularity.iter().filter(|tail| tail.backings.iter()
                    .any(|b| b.backing == roots[0].id)).count();
                assert_eq!(tails, usize::from(matches!(expected, EncoderKind::Rtx { .. })));
            }
        }
    }

    #[test]
    fn decoded_host_bytes_charges_spark_for_remote_and_host_for_rtx() {
        use crate::{plan::encoder::EncoderGpuBudget, plan::encoder::EncoderSparkBudget};
        let mut inv = inventory(StillTowerKind::Glm54);
        inv.decoded_host_bytes = 64 << 20;
        let hardware = EncoderHardware {
            v41: false,
            gpus: vec![EncoderGpuBudget { free_bytes: 96 << 30, kv_target_bytes: 0 }],
            sparks: vec![EncoderSparkBudget { rank: 0, host: "spark0".into(), idle: false, expert_bytes: 0, free_bytes: 115 << 30 }],
        };
        let mut encoder = StillEncoder::new(inv, MediaMode::Auto, 1, &hardware, 0).unwrap();
        for rtx_mount_decode in [true, false] {
            encoder.rtx_mount_decode = rtx_mount_decode;
            let (mut variables, mut components) = (Vec::new(), Vec::new());
            encoder.extend(&mut variables, &mut components, 16).unwrap();
            for (option, placement) in encoder.candidates.iter().enumerate() {
                let decodes: Vec<_> = components.iter().filter_map(|c| match &c.kind {
                    ComponentKind::Allocation { template, .. }
                        if c.activation == Activation::choice(0, option) && template.group == "vision Bf16Rows host decode" =>
                        Some(template),
                    _ => None,
                }).collect();
                match placement.kind {
                    EncoderKind::Spark { rank } => {
                        assert_eq!(decodes.len(), 1, "Spark replica always decodes on Spark (rtx_mount_decode={rtx_mount_decode})");
                        assert_eq!(decodes[0].location, Location { device: Device::Spark(rank as u8), domain: Domain::Managed });
                        assert_eq!(decodes[0].bytes, 64 << 20);
                        assert_eq!(decodes[0].lifetime, Lifetime { first: Phase::Load, last: Phase::Load });
                    }
                    EncoderKind::Rtx { .. } if rtx_mount_decode => {
                        assert_eq!(decodes.len(), 1);
                        assert_eq!(decodes[0].location, Location::HOST);
                        assert_eq!(decodes[0].bytes, 64 << 20);
                        assert_eq!(decodes[0].lifetime, Lifetime { first: Phase::Load, last: Phase::Load });
                    }
                    EncoderKind::Rtx { .. } => {
                        assert!(decodes.is_empty(), "RTX push drops coordinator mount decode");
                    }
                    EncoderKind::Off => assert!(decodes.is_empty()),
                    EncoderKind::SparkIdle { .. } => unreachable!(),
                }
            }
        }
    }

    #[test]
    fn spark_vision_charges_sm121_blas_for_blas_towers_and_page_tables_for_all_towers() {
        use crate::{plan::encoder::EncoderGpuBudget, plan::encoder::EncoderSparkBudget};
        let spark0 = Location { device: Device::Spark(0), domain: Domain::Managed };
        let hardware = EncoderHardware {
            v41: false,
            gpus: vec![EncoderGpuBudget { free_bytes: 96 << 30, kv_target_bytes: 0 }],
            sparks: vec![EncoderSparkBudget { rank: 0, host: "spark0".into(), idle: false, expert_bytes: 0, free_bytes: 115 << 30 }],
        };
        for kind in [
            StillTowerKind::Glm54,
            StillTowerKind::Pixtral,
            StillTowerKind::Kimi,
            StillTowerKind::MiniMax,
            StillTowerKind::Inkling2,
            StillTowerKind::Step5,
            StillTowerKind::Hy4,
            StillTowerKind::Hy4Flash,
        ] {
            let inv = inventory(kind);
            let expected_weights = inv.arena.bytes() as u64;
            let expected_scratch = inv.scratch;
            let encoder = StillEncoder::new(inv, MediaMode::Auto, 1, &hardware, 0).unwrap();
            let (mut variables, mut components) = (Vec::new(), Vec::new());
            encoder.extend(&mut variables, &mut components, 16).unwrap();

            for (option, placement) in encoder.candidates.iter().enumerate() {
                let choice = Activation::choice(0, option);
                let spark_dpt: Vec<u64> = components.iter().filter_map(|c| match &c.kind {
                    ComponentKind::DriverPageTables {
                        model: DriverPageTableModel::Sm121Arena,
                        location,
                        ..
                    } if c.activation == choice && *location == spark0 => {
                        Some(DriverPageTableModel::Sm121Arena.bytes(c.bytes.at(1).unwrap()))
                    }
                    _ => None,
                }).collect();
                let spark_blas_ready: u64 = components.iter().filter_map(|c| match &c.kind {
                    ComponentKind::PhysicalAllowance(a)
                        if c.activation == choice
                            && a.location == spark0
                            && a.lifetime.contains(Phase::Ready, PhaseOrder::TARGET_THEN_DRAFT) => Some(a.bytes),
                    _ => None,
                }).sum();
                match placement.kind {
                    EncoderKind::Spark { rank: 0 } => {
                        let expected_dpt: u64 = DriverPageTableModel::Sm121Arena.bytes(expected_weights)
                            + DriverPageTableModel::Sm121Arena.bytes(expected_scratch);
                        assert_eq!(spark_dpt.iter().sum::<u64>(), expected_dpt, "{kind:?}");
                        let expected_blas = if kind.uses_blas() { 67_508_224 + 158_674_944 } else { 0 };
                        assert_eq!(spark_blas_ready, expected_blas, "{kind:?}");
                    }
                    EncoderKind::Rtx { .. } | EncoderKind::Off => {
                        assert!(spark_dpt.is_empty(), "{kind:?} {:?}", placement.kind);
                        assert_eq!(spark_blas_ready, 0, "{kind:?} {:?}", placement.kind);
                    }
                    _ => unreachable!(),
                }
            }
        }
    }
}
