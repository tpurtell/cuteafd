//! Qwen's bundled vision tower as a Recipe choice: each candidate placement is
//! one option of a `Variable::Encoder`, so the shared solve admits the tower
//! beside the pool it chooses instead of a pre-solve guess at the KV target.
use cuteafd_loader_plan::{plan::encoder::EncoderKind, plan::encoder::EncoderPlacement};
use cuteafd_loader_placement::{placement::planner::Activation, placement::planner::Allocation, placement::planner::Budget, placement::planner::ByteCurve, placement::planner::Component, placement::planner::ComponentKind, placement::planner::Device, placement::planner::Domain, placement::planner::Lifetime, placement::planner::Location, placement::planner::Phase, placement::planner::PhaseOrder, placement::planner::Refusal, placement::planner::Requires, placement::planner::ResidentWeight, placement::planner::Variable, placement::planner::serving::BlasHead};
use anyhow::{ensure, Context as _, Result};
use cuteafd_core::memory_layout::Category;

pub use cuteafd_loader_placement::{placement::shared_helpers::qwen_vision_scratch_bytes, placement::shared_helpers::qwen_vision_weight_bytes, placement::shared_helpers::QWEN4_FLASH_NEXT_VISION_OUTPUT_WIDTH, placement::shared_helpers::QWEN4_MOE_VISION_OUTPUT_WIDTH};

/// Exact `RESIDENT` Spark media owners derived directly from [`QwenEncoders::extend`] for one
/// selected physical Spark rank (weights arena + scratch arena + SM121 cuBLAS handle/first-use).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SparkPlannedVision {
    pub rank: usize,
    pub weights_bytes: u64,
    pub scratch_bytes: u64,
    pub blas_bytes: u64,
}

impl SparkPlannedVision {
    /// Minimum native device reservation returned by `start_encoders` (`weights + scratch`).
    pub fn native_ledger_bytes(&self) -> u64 {
        self.weights_bytes.saturating_add(self.scratch_bytes)
    }

    /// Total `Phase::Load`-live planned Spark vision bytes (`weights + scratch + SM121 BLAS`).
    pub fn total_resident_bytes(&self) -> u64 {
        self.weights_bytes
            .saturating_add(self.scratch_bytes)
            .saturating_add(self.blas_bytes)
    }
}

/// Result of reconciling one `PostMediaPreweight` Spark rank against its exact common
/// [`QwenEncoders`] components.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SparkPostMediaReconcile {
    pub planned: SparkPlannedVision,
    pub reconciled_pre_media_free: u64,
    pub remaining_after_vision: u64,
}

/// Derive exact `Phase::Load`-live Spark vision owner bytes for `rank` from the shared
/// [`QwenEncoders::extend`] contract (never a parallel formula).
pub fn spark_planned_vision(placement: &EncoderPlacement, rank: usize) -> Result<SparkPlannedVision> {
    ensure!(
        placement.spark_ranks().contains(&rank),
        "Spark rank {rank} is not selected by encoder placement {:?}",
        placement.kind
    );
    let spark_rank = u8::try_from(rank).context("Spark encoder rank exceeds u8")?;
    let target = Location { device: Device::Spark(spark_rank), domain: Domain::Managed };
    let encoders = QwenEncoders {
        candidates: vec![placement.clone()],
        media_cache: 0,
        spark_budgets: Vec::new(),
    };
    let mut variables = Vec::new();
    let mut components = Vec::new();
    encoders
        .extend(&mut variables, &mut components, 0, BlasHead::Native, false, 1)
        .map_err(|e| anyhow::anyhow!("QwenEncoders::extend failed for Spark rank {rank}: {e}"))?;
    let mut weights_bytes = 0u64;
    let mut scratch_bytes = 0u64;
    let mut blas_bytes = 0u64;
    for component in &components {
        match &component.kind {
            ComponentKind::Allocation { template, .. }
                if template.location == target
                    && template.lifetime.contains(Phase::Load, PhaseOrder::TARGET_THEN_DRAFT) =>
            {
                let bytes = component
                    .bytes
                    .at(1)
                    .map_err(|e| anyhow::anyhow!("Spark rank {rank} encoder allocation curve: {e}"))?;
                match template.category {
                    Category::Weights => {
                        weights_bytes = weights_bytes
                            .checked_add(bytes)
                            .context("Spark vision weight byte overflow")?;
                    }
                    Category::Workspace => {
                        scratch_bytes = scratch_bytes
                            .checked_add(bytes)
                            .context("Spark vision scratch byte overflow")?;
                    }
                    _ => {}
                }
            }
            ComponentKind::Allowance(allowance) | ComponentKind::PhysicalAllowance(allowance)
                if allowance.location == target
                    && allowance.lifetime.contains(Phase::Load, PhaseOrder::TARGET_THEN_DRAFT) =>
            {
                blas_bytes = blas_bytes
                    .checked_add(allowance.bytes)
                    .context("Spark vision SM121 BLAS byte overflow")?;
            }
            _ => {}
        }
    }
    ensure!(
        weights_bytes > 0 && scratch_bytes > 0 && blas_bytes > 0,
        "Spark rank {rank} selected encoder must price nonzero weights ({weights_bytes}), scratch ({scratch_bytes}), and SM121 BLAS ({blas_bytes})"
    );
    Ok(SparkPlannedVision { rank, weights_bytes, scratch_bytes, blas_bytes })
}

/// Reconcile a `PostMediaPreweight` Spark rank sample against the exact common [`QwenEncoders`]
/// owners (`weights + scratch + SM121 BLAS`), yielding the pre-media `Phase::Load` effective
/// free baseline without double-charging already-resident media bytes and without ever
/// over-admitting past live post-media free memory:
///
/// - `remaining = reconciled - M_plan <= pre_media_free - M_plan` (preserves unmaterialized
///   lazy SM121 cuBLAS first-use bytes), AND
/// - `remaining = reconciled - M_plan <= post_media_free` (never over-admits past live free).
pub fn reconcile_spark_post_media_preweight_free(
    placement: &EncoderPlacement,
    rank: usize,
    physical_bytes: u64,
    pre_media_free: u64,
    post_media_free: u64,
    media_reserved_bytes: u64,
) -> Result<SparkPostMediaReconcile> {
    ensure!(
        physical_bytes > 0
            && pre_media_free > 0
            && pre_media_free < physical_bytes
            && post_media_free > 0
            && post_media_free < physical_bytes,
        "Spark rank {rank} post-media sample bounds invalid (pre_media={pre_media_free}, post_media={post_media_free}, physical={physical_bytes})"
    );
    let planned = spark_planned_vision(placement, rank)?;
    let min_reserved = planned.native_ledger_bytes();
    ensure!(
        media_reserved_bytes >= min_reserved,
        "Spark rank {rank} post-media reservation ({media_reserved_bytes} B) is smaller than Qwen vision tower ledger ({min_reserved} B)"
    );
    let total_planned = planned.total_resident_bytes();
    let reconciled = pre_media_free.min(post_media_free.saturating_add(total_planned));
    ensure!(
        reconciled >= total_planned,
        "Spark rank {rank} reconciled pre-media headroom ({reconciled} B) cannot fit resident vision owners ({total_planned} B)"
    );
    let remaining = reconciled - total_planned;
    // By construction: `reconciled = min(pre_media_free, post_media_free + total_planned)` and
    // `reconciled >= total_planned`, so `remaining = reconciled - total_planned` is guaranteed
    // `<= pre_media_free - total_planned` and `<= post_media_free`.
    debug_assert!(remaining <= pre_media_free - total_planned && remaining <= post_media_free);
    Ok(SparkPostMediaReconcile {
        planned,
        reconciled_pre_media_free: reconciled,
        remaining_after_vision: remaining,
    })
}

/// Candidates in preference order; the solver keeps the earliest that fits at
/// its pool (pool first: a tower never shrinks the pool). Empty means no
/// encoder variable at all.
#[derive(Debug, Clone, Default)]
pub struct QwenEncoders {
    pub candidates: Vec<EncoderPlacement>,
    /// Host embedding cache, live only while a tower is active.
    pub media_cache: u64,
    /// Spark occupancy before the candidate tower and its BLAS owners load.
    pub spark_budgets: Vec<Budget>,
}

impl QwenEncoders {
    /// Append the encoder variable and its candidates' owners. Spark towers
    /// load on their Spark worker; only RTX towers own coordinator bytes.
    pub fn extend(&self, variables: &mut Vec<Variable>, components: &mut Vec<Component>, gpus: usize,
        head: cuteafd_loader_placement::placement::planner::serving::BlasHead, external_dflash: bool, maximum_pages: u64) -> Result<(), Refusal> {
        use cuteafd_loader_placement::{placement::planner::Phase, placement::planner::PhaseOrder, placement::planner::serving::blas_components, placement::planner::serving::BlasOwners};
        if external_dflash && !(1..=2).contains(&gpus) {
            return Err(Refusal::InvalidFact("Qwen4 external DFlash2 needs one or two RTX coordinators".into()));
        }
        let mut blas = Vec::new();
        if head.bf16() {
            let target = BlasOwners { name: "Qwen owner0 target and MTP projections".into(),
                process: "coordinator".into(), thread: "qwen4/blas/serve".into(),
                location: Location::coordinator(0), gemm: head.gemm(), lt: head.lt(),
                lifetime: Lifetime { first: Phase::Warmup, last: Phase::Growth }, activation: Activation::always() };
            blas.push(target.clone());
            // External BF16 DFlash2 primes a retained GEMM vocabulary handle
            // on the same owner0 serving thread, even for a TensorLt target.
            // Native split/compact target heads (`BlasHead::Native`) launch
            // through `TargetHead::Launch` (`TargetProjection::Native`) and
            // create neither cuBLAS nor cuBLASLt backends.
            if external_dflash {
                blas.push(BlasOwners { name: "Qwen4 MoE external DFlash2 vocabulary".into(),
                    gemm: true, lt: false, lifetime: Lifetime { first: Phase::DraftLoad, last: Phase::Growth },
                    ..target });
            }
        }
        let variable = variables.len();
        if !self.candidates.is_empty() {
            variables.push(Variable::Encoder(cuteafd_loader_plan::plan::encoder::solver_options(self.candidates.iter().map(|tower| [tower]))));
        }
        for (option, encoder) in self.candidates.iter().enumerate() {
            let mut owners = Vec::new();
            match encoder.kind {
                EncoderKind::Off => {}
                EncoderKind::Rtx { gpu } if gpu < gpus => {
                    let location = Location::coordinator(gpu as u8);
                    blas.push(BlasOwners { name: format!("Qwen vision candidate {option}"),
                        process: "coordinator".into(), thread: "qwen4/blas/media".into(), location,
                        gemm: true, lt: false, lifetime: Lifetime::RESIDENT,
                        activation: Activation::choice(variable, option) });
                    for (part, bytes, category) in [("weights", encoder.weights, Category::Weights),
                        ("scratch", encoder.scratch, Category::Workspace)] {
                        if bytes == 0 { continue; }
                        let id = format!("qwen.encoder.{option}.{part}");
                        let owner = Allocation::buffer(id.clone(), location, bytes,
                            Lifetime::RESIDENT, category, if part == "weights" { cuteafd_loader_placement::media::still_tower::vision_weight_arena_label() } else { "vision scratch" });
                        if part == "weights" {
                            owners.push(Component::resident_weight(ResidentWeight::from_allocation(&owner,
                                cuteafd_loader_placement::placement::ResidentWeights(bytes)), ByteCurve::fixed(bytes, maximum_pages)));
                        }
                        owners.push(Component::allocation(owner, ByteCurve::fixed(bytes, maximum_pages), false, maximum_pages));
                        // `vision_runtime.cu` issues one direct cudaMalloc for weights and one for scratch+blas_workspace.
                        if let Some(tail) = cuteafd_loader_placement::placement::planner::exact_owner_tail(
                            format!("{id}.tail"), id, location, Lifetime::RESIDENT, vec![bytes], maximum_pages,
                        )? {
                            owners.push(tail);
                        }
                    }
                }
                EncoderKind::Rtx { gpu } => return Err(Refusal::InvalidFact(format!(
                    "Qwen encoder candidate names coordinator {gpu} outside {gpus} owners"))),
                EncoderKind::Spark { .. } => {
                    for rank in encoder.spark_ranks() {
                        let location = Location { device: cuteafd_loader_placement::placement::planner::Device::Spark(rank as u8),
                            domain: cuteafd_loader_placement::placement::planner::Domain::Managed };
                        blas.push(BlasOwners { name: format!("Qwen vision {option}/worker{rank}"),
                            process: format!("qwen-media-worker-{rank}"), thread: "qwen4/blas/media".into(),
                            location, gemm: true, lt: false, lifetime: Lifetime::RESIDENT,
                            activation: Activation::choice(variable, option) });
                        for (part, bytes, category) in [("tower", encoder.weights, Category::Weights),
                            ("scratch", encoder.scratch, Category::Workspace)] {
                            let owner = Allocation::buffer(format!("qwen.encoder.{option}.spark{rank}.{part}"),
                                location, bytes, Lifetime::RESIDENT, category, if part == "tower" { cuteafd_loader_placement::media::still_tower::vision_weight_arena_label() } else { "vision scratch" });
                            owners.push(Component::allocation(owner, ByteCurve::fixed(bytes, maximum_pages), false, maximum_pages));
                        }
                    }
                }
                EncoderKind::SparkIdle { .. } => {}
            }
            if encoder.kind != EncoderKind::Off && self.media_cache > 0 {
                owners.push(Component::allocation(Allocation::buffer(format!("qwen.encoder.{option}.media"),
                    Location::HOST, self.media_cache, Lifetime::TARGET, Category::Embedding, "media/embedding-cache"),
                    ByteCurve::fixed(self.media_cache, maximum_pages), false, maximum_pages));
            }
            for mut owner in owners {
                owner.activation = Activation::choice(variable, option);
                components.push(owner);
            }
        }
        for arch in ["sm_120", "sm_121"] {
            let owners = blas.iter().filter(|owner|
                matches!(owner.location.device, cuteafd_loader_placement::placement::planner::Device::Coordinator(_))
                    == (arch == "sm_120")).cloned().collect::<Vec<_>>();
            components.extend(blas_components(arch, &owners, maximum_pages, PhaseOrder::TARGET_THEN_DRAFT)?);
        }
        Ok(())
    }

    /// Enforce the shared retained-worker contract for every Spark encoder candidate
    /// (`StillEncoder::require_spark_worker`): no vision-only idle Spark admission.
    pub fn require_spark_worker(&self, variables: &[Variable], requires: &mut Vec<Requires>) {
        cuteafd_loader_plan::placement::still_encoder::require_spark_worker_for(&self.candidates, variables, requires);
    }

    /// The admitted candidate, with the solver's reason when Auto chose Off.
    pub fn admitted(&self, solved: &cuteafd_loader_placement::placement::planner::ResolvedPlan) -> Option<EncoderPlacement> {
        let index = solved.decisions.encoder?;
        let mut encoder = self.candidates.get(index)?.clone();
        let declined = self.candidates.iter().any(|candidate| candidate.kind != EncoderKind::Off);
        if encoder.kind == EncoderKind::Off && declined {
            let reasons = solved.encoder_diagnostics.iter().map(|(reason, _)| reason.as_str())
                .collect::<Vec<_>>().join("; ");
            encoder.reason = format!("Auto disabled image input to preserve the KV pool floor: {reasons}; free memory or choose a smaller layout");
            encoder.shortfall = solved.encoder_diagnostics.iter().map(|(_, bytes)| *bytes)
                .filter(|bytes| *bytes > 0).min().unwrap_or(0);
        }
        Some(encoder)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_placement::{placement::planner::ComponentKind, placement::planner::Phase, placement::planner::PhaseOrder, placement::planner::serving::BlasHead};

    #[test]
    fn blas_target_is_root_only_and_media_is_a_distinct_thread() {
        for head in [BlasHead::Native, BlasHead::TensorLt, BlasHead::Gemm] {
            for encoder in [EncoderKind::Off, EncoderKind::Rtx { gpu: 0 },
                EncoderKind::Rtx { gpu: 1 }, EncoderKind::Spark { rank: 2 }] {
                let encoders = QwenEncoders { candidates: vec![EncoderPlacement { kind: encoder.clone(),
                    weights: 1024, scratch: 4096, replicas: vec![], reason: "test".into(), shortfall: 0 }],
                    media_cache: 0, ..Default::default() };
                let mut components = Vec::new();
                encoders.extend(&mut vec![], &mut components, 2, head, false, 16).unwrap();
                let packed = components.iter().filter_map(|component| match &component.kind {
                    ComponentKind::Allocation { template, .. } if template.category == Category::Weights => Some(template),
                    _ => None,
                }).collect::<Vec<_>>();
                assert_eq!(packed.len(), usize::from(encoder != EncoderKind::Off));
                for owner in packed {
                    assert_eq!(owner.group, cuteafd_loader_placement::media::still_tower::vision_weight_arena_label());
                    assert_eq!(owner.bytes, 1024);
                }
                let handles = |location| components.iter().filter_map(|component| match &component.kind {
                    ComponentKind::PhysicalAllowance(owner) if owner.location == location
                        && owner.source.starts_with("cuBLAS handles:")
                        && owner.lifetime.contains(Phase::Ready, PhaseOrder::TARGET_THEN_DRAFT) => Some(owner.bytes),
                    _ => None,
                }).sum::<u64>();
                assert_eq!(handles(Location::coordinator(0)),
                    u64::from(head.gemm()) * (64 << 20)
                        + u64::from(encoder == EncoderKind::Rtx { gpu: 0 }) * (64 << 20));
                assert_eq!(handles(Location::coordinator(1)),
                    u64::from(encoder == EncoderKind::Rtx { gpu: 1 }) * (64 << 20));
                assert_eq!(handles(Location { device: cuteafd_loader_placement::placement::planner::Device::Spark(2),
                    domain: cuteafd_loader_placement::placement::planner::Domain::Managed }),
                    u64::from(encoder == EncoderKind::Spark { rank: 2 }) * 67_508_224);
            }
        }
    }

    #[test]
    fn external_dflash_blas_is_one_owner0_handle_from_draft_load() -> Result<(), Refusal> {
        use cuteafd_loader_placement::{placement::planner::serving::BLAS_INITIALIZATION_OWNER, placement::planner::serving::CUBLAS_HANDLE_OWNER};
        let order = PhaseOrder::TARGET_THEN_DRAFT;
        for (head, draft) in [
            (BlasHead::Native, false),
            (BlasHead::Native, true),
            (BlasHead::TensorLt, false),
            (BlasHead::Gemm, false),
            (BlasHead::TensorLt, true),
            (BlasHead::Gemm, true),
        ] {
            for encoder in [EncoderKind::Off, EncoderKind::Rtx { gpu: 0 }, EncoderKind::Spark { rank: 2 }] {
                let encoders = QwenEncoders { candidates: vec![EncoderPlacement { kind: encoder.clone(),
                    weights: 1024, scratch: 4096, replicas: vec![], reason: "test".into(), shortfall: 0 }],
                    media_cache: 0, ..Default::default() };
                let mut components = Vec::new();
                encoders.extend(&mut vec![], &mut components, 1, head, draft, 16)?;
                for &phase in order.phases() {
                    let matching = |location, prefix: &str| components.iter().filter_map(|component| match &component.kind {
                        ComponentKind::PhysicalAllowance(owner) if owner.location == location
                            && owner.source.starts_with(prefix) && owner.lifetime.contains(phase, order) => Some(owner.bytes),
                        _ => None,
                    }).collect::<Vec<_>>();
                    let target_live = head.bf16() && order.at_or_before(Phase::Warmup, phase);
                    let draft_live = head.bf16() && draft && order.at_or_before(Phase::DraftLoad, phase);
                    let media_rtx = encoder == (EncoderKind::Rtx { gpu: 0 });
                    let serving_handle = (head.gemm() && target_live) || draft_live;
                    let handles = matching(Location::coordinator(0), CUBLAS_HANDLE_OWNER);
                    assert_eq!(handles, vec![64 << 20; usize::from(serving_handle) + usize::from(media_rtx)],
                        "{head:?} {draft} {encoder:?} {phase:?}");
                    assert_eq!(matching(Location::coordinator(0), BLAS_INITIALIZATION_OWNER),
                        if target_live || draft_live || media_rtx { vec![2 << 20] } else { vec![] });
                    assert!(matching(Location::coordinator(1), CUBLAS_HANDLE_OWNER).is_empty());
                    let spark = Location { device: cuteafd_loader_placement::placement::planner::Device::Spark(2),
                        domain: cuteafd_loader_placement::placement::planner::Domain::Managed };
                    assert_eq!(matching(spark, CUBLAS_HANDLE_OWNER),
                        if encoder == (EncoderKind::Spark { rank: 2 }) { vec![67_508_224] } else { vec![] });
                }
            }
        }
        let encoders = QwenEncoders::default();
        // Two RTX keep the drafter's vocabulary handle on owner 0 beside the head (#551):
        // the same owners as one RTX, none on owner 1; Native heads create no serving BLAS owners.
        for head in [BlasHead::Native, BlasHead::TensorLt, BlasHead::Gemm] {
            let (mut one, mut two) = (Vec::new(), Vec::new());
            encoders.extend(&mut vec![], &mut one, 1, head, true, 16)?;
            encoders.extend(&mut vec![], &mut two, 2, head, true, 16)?;
            assert_eq!(format!("{one:?}"), format!("{two:?}"), "{head:?}");
            if head == BlasHead::Native {
                assert!(one.is_empty(), "Native head with external DFlash2 and no vision must add zero BLAS owners");
            }
        }
        assert!(encoders.extend(&mut vec![], &mut vec![], 0, BlasHead::Native, true, 16).is_err());
        assert!(encoders.extend(&mut vec![], &mut vec![], 3, BlasHead::TensorLt, true, 16).is_err());
        assert!(encoders.extend(&mut vec![], &mut vec![], 3, BlasHead::Native, true, 16).is_err());
        Ok(())
    }

    #[test]
    fn vision_pricing_matches_flashnext_2560_and_moe_2048() {
        assert_eq!(qwen_vision_weight_bytes(QWEN4_FLASH_NEXT_VISION_OUTPUT_WIDTH), 898_680_904);
        assert_eq!(qwen_vision_weight_bytes(QWEN4_MOE_VISION_OUTPUT_WIDTH), 893_960_264);
        assert_eq!(
            qwen_vision_scratch_bytes(cuteafd_loader_io::media::QWEN_MAX_IMAGE_TOKENS as u64, QWEN4_FLASH_NEXT_VISION_OUTPUT_WIDTH),
            447_778_048
        );
        assert_eq!(
            qwen_vision_scratch_bytes(cuteafd_loader_io::media::QWEN_MAX_IMAGE_TOKENS as u64, QWEN4_MOE_VISION_OUTPUT_WIDTH),
            438_340_864
        );
        assert_eq!(
            qwen_vision_scratch_bytes(cuteafd_loader_io::media::QWEN_MAX_IMAGE_TOKENS as u64, QWEN4_FLASH_NEXT_VISION_OUTPUT_WIDTH),
            cuteafd_loader_plan::plan::layout::qwen_scratch_bytes(cuteafd_loader_io::media::QWEN_MAX_IMAGE_TOKENS as u64)
        );
    }

    #[test]
    fn shared_spark_post_media_reconciliation_binds_selected_nonzero_rank_at_one_byte_boundary() -> Result<()> {
        let placement = EncoderPlacement {
            kind: EncoderKind::Spark { rank: 2 },
            weights: qwen_vision_weight_bytes(QWEN4_MOE_VISION_OUTPUT_WIDTH),
            scratch: qwen_vision_scratch_bytes(
                cuteafd_loader_io::media::QWEN_MAX_IMAGE_TOKENS as u64,
                QWEN4_MOE_VISION_OUTPUT_WIDTH,
            ),
            replicas: vec![],
            reason: "test".into(),
            shortfall: 0,
        };
        let planned = spark_planned_vision(&placement, 2)?;
        assert_eq!(planned.weights_bytes, 893_960_264);
        assert_eq!(planned.scratch_bytes, 438_340_864);
        assert!(planned.blas_bytes > 0);
        // Non-selected rank must fail closed.
        assert!(spark_planned_vision(&placement, 0).is_err());

        let physical = 121u64 << 30;
        let pre_media_free = 100u64 << 30;
        let total = planned.total_resident_bytes();
        let min_reserved = planned.native_ledger_bytes();
        let post_media_free = pre_media_free - total;

        let exact = reconcile_spark_post_media_preweight_free(
            &placement, 2, physical, pre_media_free, post_media_free, min_reserved,
        )?;
        assert_eq!(exact.reconciled_pre_media_free, pre_media_free);
        assert_eq!(exact.remaining_after_vision, post_media_free);

        // One byte of extra post-media occupancy tightens the effective baseline by one byte.
        let tighter = reconcile_spark_post_media_preweight_free(
            &placement, 2, physical, pre_media_free, post_media_free - 1, min_reserved,
        )?;
        assert_eq!(tighter.reconciled_pre_media_free, pre_media_free - 1);
        assert_eq!(tighter.remaining_after_vision, post_media_free - 1);

        // Unmaterialized lazy SM121 cuBLAS stays bounded by pre_media_free.
        let lazy = reconcile_spark_post_media_preweight_free(
            &placement, 2, physical, pre_media_free - 1, post_media_free + planned.blas_bytes, min_reserved,
        )?;
        assert_eq!(lazy.reconciled_pre_media_free, pre_media_free - 1);
        assert_eq!(lazy.remaining_after_vision, pre_media_free - 1 - total);

        // Under-reported reservation, non-selected rank, and out-of-range samples fail closed.
        assert!(reconcile_spark_post_media_preweight_free(
            &placement, 2, physical, pre_media_free, post_media_free, min_reserved - 1,
        ).is_err());
        assert!(reconcile_spark_post_media_preweight_free(
            &placement, 0, physical, pre_media_free, post_media_free, min_reserved,
        ).is_err());
        assert!(reconcile_spark_post_media_preweight_free(
            &placement, 2, physical, physical, post_media_free, min_reserved,
        ).is_err());
        assert!(reconcile_spark_post_media_preweight_free(
            &placement, 2, physical, pre_media_free, 0, min_reserved,
        ).is_err());
        Ok(())
    }
}
