//! Checked-`u64` Net Complete-Bundle Admission & RACT Grant Reconciliation (`#1521` §2).
//!
//! Computes minimum and target logical KV capacity in **complete native allocation units**
//! (`64`-tok on GLM-5.4, `256`-tok on GLM-5.3-Flash), limited strictly by the **scarcest
//! component vault** after observing actual per-rank RACT grants and subtracting every reserved
//! hot frame and reserved vault slot — strictly BEFORE handing freed card VRAM to `#1520`.

use super::{BackingTier, KvPagingError};
use cuteafd_core::remote_arena::{
    KvBankPage, KvVaultLayout, REMOTE_ARENA_THP_BYTES,
};
use cuteafd_core::unqualified_work::{warn_unqualified_work, UnqualifiedWorkWarning};
use cuteafd_core::{BmsPageLayout, KV_BMS_PAGE_VERSION};

/// Structured `[UNQUALIFIED_WORK]` area name for `#1521` sparse KV paging / tiering.
pub const SPARSE_KV_PAGING_AREA: &str = "sparse_kv_paging";

/// `#1518` Spark export ring reservation deducted from each Spark rank before KV arena planning
/// (`8 MiB`, per R2.1 §2).
pub const SPARK_EXPERT_PULL_EXPORT_RING_BYTES: u64 = 8 << 20;

/// `#1518` Spark export ring RDMA registration overhead (`4 KiB`, per R2.1 §2).
pub const SPARK_EXPERT_PULL_REG_OVERHEAD_BYTES: u64 = 4 << 10;

/// Per-rank Spark memory deductions applied BEFORE `plan_spark_kv_arena` (§2).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SparkLeftoverInput {
    pub rank_usable_bytes: u64,
    pub routed_expert_bytes: u64,
    pub sm121_pte_bytes: u64,
    pub spark_worker_process_resident_bytes: u64,
    pub spark_io_and_workspace_bytes: u64,
    pub vision_tower_bytes: u64,
    pub expert_pull_export_ring_bytes: u64,
    pub expert_pull_registration_bytes: u64,
}

/// Computes exact per-rank Spark leftover bytes available for `plan_spark_kv_arena` using checked
/// `u64` arithmetic. Returns `0` when deductions exceed `rank_usable_bytes`.
pub fn compute_spark_per_rank_leftover(input: SparkLeftoverInput) -> Result<u64, KvPagingError> {
    let deductions = [
        input.routed_expert_bytes,
        input.sm121_pte_bytes,
        input.spark_worker_process_resident_bytes,
        input.spark_io_and_workspace_bytes,
        input.vision_tower_bytes,
        input.expert_pull_export_ring_bytes,
        input.expert_pull_registration_bytes,
    ];
    let mut total = 0u64;
    for d in deductions {
        total = total
            .checked_add(d)
            .ok_or(KvPagingError::Overflow("spark_leftover_deductions"))?;
    }
    Ok(input.rank_usable_bytes.saturating_sub(total))
}

/// One homogeneous `#1519` component vault required for every complete native allocation unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ComponentVaultSpec {
    pub name: &'static str,
    pub page: KvBankPage,
    /// Homogeneous banks co-located in one dense vault slot (`KvVaultLayout::group_banks`).
    pub group_banks: u32,
    /// Dense vault slots consumed by ONE complete native allocation unit for this component.
    ///
    /// - GLM-5.4 (`64`-tok native unit): `1` for latent (`78` banks), `1` for index (`21` banks).
    /// - GLM-5.3-Flash (`256`-tok native unit): `4` for latent (`4 × 64`-tok segments across
    ///   `11` MLA banks), `1` for pool-keys (`64 × 132 B` across `11` MLA banks), `4` (or `1`)
    ///   for full index keys (`256 × 512 B` across `11` MLA banks).
    pub slots_per_native_unit: u64,
    /// Reserved vault slots in this component (migration staging / padding), subtracted from gross
    /// capacity BEFORE computing net complete bundles.
    pub reserved_slots: u64,
}

impl ComponentVaultSpec {
    /// Bytes stored per single dense vault slot (`group_banks * page_bytes`), checked `u64`.
    pub fn slot_bytes(&self) -> Result<u64, KvPagingError> {
        self.page
            .page_bytes
            .checked_mul(u64::from(self.group_banks))
            .ok_or(KvPagingError::Overflow("component_slot_bytes"))
    }

    /// Bytes stored per complete native allocation unit (`slot_bytes * slots_per_native_unit`).
    pub fn native_unit_bytes(&self) -> Result<u64, KvPagingError> {
        self.slot_bytes()?
            .checked_mul(self.slots_per_native_unit)
            .ok_or(KvPagingError::Overflow("component_native_unit_bytes"))
    }

    /// Validates that `self` forms a non-empty, overflow-free component spec.
    pub fn validate(&self) -> Result<(), KvPagingError> {
        if self.group_banks == 0 || self.slots_per_native_unit == 0 {
            return Err(KvPagingError::InvalidConfig(format!(
                "component '{}' has zero group_banks or slots_per_native_unit",
                self.name
            )));
        }
        // Validate KvBankPage via a 1-slot, 1-rank KvVaultLayout.
        KvVaultLayout::new(1, self.group_banks, self.page, 1).map_err(|e| {
            KvPagingError::InvalidConfig(format!("invalid component '{}' page: {e}", self.name))
        })?;
        self.native_unit_bytes()?;
        Ok(())
    }
}

/// Complete multi-vault KV geometry of a target model family.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FamilyKvTierSpec {
    pub family: &'static str,
    pub kv_format: &'static str,
    /// Complete native allocation unit in tokens (`64` on GLM-5.4, `256` on GLM-5.3-Flash).
    pub native_unit_rows: u16,
    pub components: Vec<ComponentVaultSpec>,
}

impl FamilyKvTierSpec {
    /// Validates family spec invariants.
    pub fn validate(&self) -> Result<(), KvPagingError> {
        if self.native_unit_rows == 0 {
            return Err(KvPagingError::InvalidConfig(format!(
                "family '{}' native_unit_rows must be positive",
                self.family
            )));
        }
        if self.components.is_empty() {
            return Err(KvPagingError::InvalidConfig(format!(
                "family '{}' must declare at least one component vault",
                self.family
            )));
        }
        for comp in &self.components {
            comp.validate()?;
        }
        Ok(())
    }

    /// Total bytes across all required components for ONE complete native allocation unit.
    pub fn native_unit_bytes(&self) -> Result<u64, KvPagingError> {
        let mut total = 0u64;
        for comp in &self.components {
            total = total
                .checked_add(comp.native_unit_bytes()?)
                .ok_or(KvPagingError::Overflow("family_native_unit_bytes"))?;
        }
        Ok(total)
    }

    /// Exact integer bytes per token (`native_unit_bytes / native_unit_rows`).
    pub fn bytes_per_token(&self) -> Result<u64, KvPagingError> {
        let unit_bytes = self.native_unit_bytes()?;
        let rows = u64::from(self.native_unit_rows);
        if rows == 0 {
            return Err(KvPagingError::InvalidConfig("zero native_unit_rows".into()));
        }
        Ok(unit_bytes / rows)
    }

    /// GLM-5.4 FP8 (`64`-tok native unit): `78` latent (`41,984 B/bank`, `51,168 B/tok`) + `21`
    /// index (`8,448 B/bank`, `2,772 B/tok`) = `53,940 B/tok`.
    pub fn glm54_fp8(reserved_vault_slots: u64) -> Self {
        Self {
            family: "glm54",
            kv_format: "fp8",
            native_unit_rows: 64,
            components: vec![
                ComponentVaultSpec {
                    name: "latent",
                    page: KvBankPage {
                        page_bytes: 64 * 656,
                        records_per_page: 64,
                        record_bytes: 656,
                        format_version: 1,
                        bms: None,
                    },
                    group_banks: 78,
                    slots_per_native_unit: 1,
                    reserved_slots: reserved_vault_slots,
                },
                ComponentVaultSpec {
                    name: "index",
                    page: KvBankPage {
                        page_bytes: 64 * 132,
                        records_per_page: 64,
                        record_bytes: 132,
                        format_version: 1,
                        bms: None,
                    },
                    group_banks: 21,
                    slots_per_native_unit: 1,
                    reserved_slots: reserved_vault_slots,
                },
            ],
        }
    }

    /// GLM-5.4 BF16 (`64`-tok native unit): `78` latent (`73,728 B/bank`) + `21` index (`8,448 B/bank`).
    pub fn glm54_bf16(reserved_vault_slots: u64) -> Self {
        Self {
            family: "glm54",
            kv_format: "bf16",
            native_unit_rows: 64,
            components: vec![
                ComponentVaultSpec {
                    name: "latent",
                    page: KvBankPage {
                        page_bytes: 64 * 1152,
                        records_per_page: 64,
                        record_bytes: 1152,
                        format_version: 1,
                        bms: None,
                    },
                    group_banks: 78,
                    slots_per_native_unit: 1,
                    reserved_slots: reserved_vault_slots,
                },
                ComponentVaultSpec {
                    name: "index",
                    page: KvBankPage {
                        page_bytes: 64 * 132,
                        records_per_page: 64,
                        record_bytes: 132,
                        format_version: 1,
                        bms: None,
                    },
                    group_banks: 21,
                    slots_per_native_unit: 1,
                    reserved_slots: reserved_vault_slots,
                },
            ],
        }
    }

    /// GLM-5.4 BMS (`i4m`/`i4mr`, `64`-tok native unit): `78` BMS latent banks + `21` index banks.
    pub fn glm54_bms(
        kv_format: &'static str,
        bms: BmsPageLayout,
        reserved_vault_slots: u64,
    ) -> Self {
        Self {
            family: "glm54",
            kv_format,
            native_unit_rows: 64,
            components: vec![
                ComponentVaultSpec {
                    name: "latent",
                    page: KvBankPage {
                        page_bytes: bms.stride() as u64,
                        records_per_page: bms.rows as u64,
                        record_bytes: bms.record as u64,
                        format_version: KV_BMS_PAGE_VERSION,
                        bms: Some(bms),
                    },
                    group_banks: 78,
                    slots_per_native_unit: 1,
                    reserved_slots: reserved_vault_slots,
                },
                ComponentVaultSpec {
                    name: "index",
                    page: KvBankPage {
                        page_bytes: 64 * 132,
                        records_per_page: 64,
                        record_bytes: 132,
                        format_version: 1,
                        bms: None,
                    },
                    group_banks: 21,
                    slots_per_native_unit: 1,
                    reserved_slots: reserved_vault_slots,
                },
            ],
        }
    }

    /// GLM-5.3-Flash (`256`-tok native unit, `glmf_cache.rs:52,76-89,192,257`):
    /// - Compact (`full_index = false`): `11` MLA (`4×64`-tok segments × `528 B`, `5,808 B/tok`) +
    ///   `11` pool-key pages (`64 × 132 B = 8,448 B`, `363 B/tok`) = **`6,171 B/tok`**.
    /// - Full index (`full_index = true`): adds `11` full index key banks (`4×64` × `512 B`,
    ///   `5,632 B/tok`) = **`11,803 B/tok`**.
    pub fn glm53_flash_fp8(full_index: bool, reserved_vault_units: u64) -> Self {
        let mut components = vec![
            ComponentVaultSpec {
                name: "latent",
                page: KvBankPage {
                    page_bytes: 64 * 528,
                    records_per_page: 64,
                    record_bytes: 528,
                    format_version: 1,
                    bms: None,
                },
                group_banks: 11,
                slots_per_native_unit: 4,
                reserved_slots: reserved_vault_units.saturating_mul(4),
            },
            ComponentVaultSpec {
                name: "pool_keys",
                page: KvBankPage {
                    page_bytes: 64 * 132,
                    records_per_page: 64,
                    record_bytes: 132,
                    format_version: 1,
                    bms: None,
                },
                group_banks: 11,
                slots_per_native_unit: 1,
                reserved_slots: reserved_vault_units,
            },
        ];
        if full_index {
            components.push(ComponentVaultSpec {
                name: "full_index_keys",
                page: KvBankPage {
                    page_bytes: 64 * 512,
                    records_per_page: 64,
                    record_bytes: 512,
                    format_version: 1,
                    bms: None,
                },
                group_banks: 11,
                slots_per_native_unit: 4,
                reserved_slots: reserved_vault_units.saturating_mul(4),
            });
        }
        Self {
            family: "glm5_flash",
            kv_format: if full_index {
                "fp8_full_index"
            } else {
                "fp8_compact_index"
            },
            native_unit_rows: 256,
            components,
        }
    }
}

/// Per-component accounting row inside a reconciled net-bundle admission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ComponentBundleAccounting {
    pub name: &'static str,
    /// Physical `#1519` vault layout (`None` when `gross_slots == 0` in a zero-bundle plan).
    pub layout: Option<KvVaultLayout>,
    pub gross_slots: u64,
    pub reserved_slots: u64,
    pub net_slots: u64,
    pub slots_per_native_unit: u64,
    pub net_complete_units: u64,
    pub per_rank_reservation_bytes: u64,
}

/// Input to RACT partition & net-bundle reconciliation (`§2`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RactPartitionRequest {
    pub spec: FamilyKvTierSpec,
    pub tier: BackingTier,
    pub topology: String,
    pub ranks: usize,
    /// Observed equal per-rank RACT grant in bytes (`attach_kv` result).
    pub grant_per_rank: u64,
    /// Bottom-up ordinary prefix `SlabPool` bytes reserved per rank (`[0 .. prefix_per_rank)`).
    pub prefix_per_rank: u64,
    /// Gross card hot KV allocation units (`64`-tok or `256`-tok native units).
    pub hot_card_units: u64,
    /// Reserved hot card units (padding / active marks / staging) deducted from net capacity.
    pub reserved_hot_units: u64,
    /// Minimum required net logical token capacity (`KV_MIN_TOKENS`).
    pub kv_min_tokens: u64,
    /// Target logical token capacity (`KV_TARGET_TOKENS`, default 2M).
    pub kv_target_tokens: u64,
    /// Whether this `(family, tier, kv_format, topology, virtual_tokens)` cell is already measured.
    pub hardware_verified: bool,
}

/// Verified, reconciled net-bundle capacity plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NetBundleAdmission {
    pub family: &'static str,
    pub tier: BackingTier,
    pub native_unit_rows: u16,
    pub ranks: usize,
    pub grant_per_rank: u64,
    pub prefix_per_rank: u64,
    pub total_vault_per_rank: u64,
    /// Exact cap handed to `HostCache::SlabPool`: `ranks * floor_thp(grant_per_rank - total_vault_per_rank)`.
    pub slab_pool_cluster_bytes: u64,
    pub components: Vec<ComponentBundleAccounting>,
    /// Name of the scarcest component limiting complete vault bundles.
    pub scarcest_component: &'static str,
    pub gross_hot_units: u64,
    pub reserved_hot_units: u64,
    pub net_hot_units: u64,
    pub net_vault_units: u64,
    pub net_hot_tokens: u64,
    pub net_vault_tokens: u64,
    pub net_logical_tokens: u64,
    pub unqualified_warning: Option<UnqualifiedWorkWarning>,
}

/// Fail-closed outcome of RACT net-bundle reconciliation (§2).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RactAdmissionOutcome {
    Admitted(NetBundleAdmission),
    DeclinedAndReleased {
        reason: String,
        net_logical_tokens: u64,
        kv_min_tokens: u64,
    },
}

impl RactAdmissionOutcome {
    pub fn admitted(&self) -> Option<&NetBundleAdmission> {
        match self {
            Self::Admitted(plan) => Some(plan),
            Self::DeclinedAndReleased { .. } => None,
        }
    }
}

/// Builds a structured `[UNQUALIFIED_WORK]` warning for an unmeasured feasible `#1521` cell.
pub fn build_unqualified_work_warning(
    family: &'static str,
    tier: BackingTier,
    kv_format: &str,
    topology: &str,
    virtual_tokens: u64,
) -> UnqualifiedWorkWarning {
    let cell = format!(
        "tier={}/kv={}/topology={}/virtual_tokens={}",
        tier.label(),
        kv_format,
        topology,
        virtual_tokens
    );
    UnqualifiedWorkWarning::new(
        SPARSE_KV_PAGING_AREA,
        family,
        cell,
        "feasible KV tiering cell has not been hardware-qualified yet; proceeding without allowlist block",
    )
}

/// Evaluates explicit per-component gross slot counts against an observed RACT `grant_per_rank`.
///
/// Enforces:
/// 1. `prefix_per_rank + sum(layout_c.per_rank_reservation_bytes()) <= grant_per_rank` fail-closed.
/// 2. Subtracts every component's `reserved_slots` and `reserved_hot_units` BEFORE counting
///    complete native bundles.
/// 3. Takes `min` across ALL required components (`scarcest_component` governs).
/// 4. Declines fail-closed (`DeclinedAndReleased`) whenever `net_logical_tokens < kv_min_tokens`
///    (including gross == min with nonzero reserves!).
pub fn evaluate_explicit_vault_bundles(
    req: &RactPartitionRequest,
    explicit_gross_slots: &[u64],
) -> Result<RactAdmissionOutcome, KvPagingError> {
    req.spec.validate()?;
    if req.ranks == 0 {
        return Err(KvPagingError::InvalidConfig("ranks must be positive".into()));
    }
    if explicit_gross_slots.len() != req.spec.components.len() {
        return Err(KvPagingError::InvalidConfig(format!(
            "explicit_gross_slots len {} != components len {}",
            explicit_gross_slots.len(),
            req.spec.components.len()
        )));
    }
    if req.prefix_per_rank > req.grant_per_rank {
        return Ok(RactAdmissionOutcome::DeclinedAndReleased {
            reason: format!(
                "prefix_per_rank ({} B) exceeds observed RACT grant_per_rank ({} B)",
                req.prefix_per_rank, req.grant_per_rank
            ),
            net_logical_tokens: 0,
            kv_min_tokens: req.kv_min_tokens,
        });
    }

    let mut components = Vec::with_capacity(req.spec.components.len());
    let mut total_vault_per_rank = 0u64;
    let mut scarcest_units = u64::MAX;
    let mut scarcest_name = req.spec.components[0].name;

    for (spec, &gross_slots) in req.spec.components.iter().zip(explicit_gross_slots) {
        let (layout, per_rank) = if gross_slots == 0 {
            if spec.reserved_slots > 0 {
                return Ok(RactAdmissionOutcome::DeclinedAndReleased {
                    reason: format!(
                        "component '{}' has 0 gross vault slots (< {} reserved slots) under observed RACT grant {} B/rank",
                        spec.name, spec.reserved_slots, req.grant_per_rank
                    ),
                    net_logical_tokens: net_hot_tokens_only(req)?,
                    kv_min_tokens: req.kv_min_tokens,
                });
            }
            (None, 0u64)
        } else {
            let layout = KvVaultLayout::new(gross_slots, spec.group_banks, spec.page, req.ranks)
                .map_err(|e| {
                    KvPagingError::InvalidConfig(format!("component '{}' layout failed: {e}", spec.name))
                })?;
            let per_rank = layout.per_rank_reservation_bytes();
            (Some(layout), per_rank)
        };
        total_vault_per_rank = total_vault_per_rank
            .checked_add(per_rank)
            .ok_or(KvPagingError::Overflow("total_vault_per_rank"))?;

        let net_slots = gross_slots.saturating_sub(spec.reserved_slots);
        let net_complete_units = net_slots / spec.slots_per_native_unit;
        if net_complete_units < scarcest_units {
            scarcest_units = net_complete_units;
            scarcest_name = spec.name;
        }
        components.push(ComponentBundleAccounting {
            name: spec.name,
            layout,
            gross_slots,
            reserved_slots: spec.reserved_slots,
            net_slots,
            slots_per_native_unit: spec.slots_per_native_unit,
            net_complete_units,
            per_rank_reservation_bytes: per_rank,
        });
    }

    let combined = req
        .prefix_per_rank
        .checked_add(total_vault_per_rank)
        .ok_or(KvPagingError::Overflow("prefix_plus_vault_per_rank"))?;
    if combined > req.grant_per_rank {
        return Ok(RactAdmissionOutcome::DeclinedAndReleased {
            reason: format!(
                "prefix_per_rank ({} B) + total_vault_per_rank ({} B) = {} B exceeds observed RACT grant_per_rank ({} B)",
                req.prefix_per_rank, total_vault_per_rank, combined, req.grant_per_rank
            ),
            net_logical_tokens: net_hot_tokens_only(req)?,
            kv_min_tokens: req.kv_min_tokens,
        });
    }

    let net_hot_units = req.hot_card_units.saturating_sub(req.reserved_hot_units);
    let unit_rows = u64::from(req.spec.native_unit_rows);
    let net_hot_tokens = net_hot_units
        .checked_mul(unit_rows)
        .ok_or(KvPagingError::Overflow("net_hot_tokens"))?;
    let net_vault_units = if scarcest_units == u64::MAX {
        0
    } else {
        scarcest_units
    };
    let net_vault_tokens = net_vault_units
        .checked_mul(unit_rows)
        .ok_or(KvPagingError::Overflow("net_vault_tokens"))?;
    let net_logical_tokens = net_hot_tokens
        .checked_add(net_vault_tokens)
        .ok_or(KvPagingError::Overflow("net_logical_tokens"))?;

    if net_logical_tokens < req.kv_min_tokens {
        return Ok(RactAdmissionOutcome::DeclinedAndReleased {
            reason: format!(
                "net logical capacity {net_logical_tokens} tokens (hot={net_hot_tokens}, vault={net_vault_tokens}, scarcest='{scarcest_name}') is below KV_MIN_TOKENS={} after reserves and RACT grant {} B/rank",
                req.kv_min_tokens, req.grant_per_rank
            ),
            net_logical_tokens,
            kv_min_tokens: req.kv_min_tokens,
        });
    }

    // Remaining per-rank space available for bottom-up SlabPool (`grant - vault`), floored to
    // whole THP stripes so prefix chunks never enter a vault reservation.
    let available_prefix_per_rank = req.grant_per_rank.saturating_sub(total_vault_per_rank);
    let thp = REMOTE_ARENA_THP_BYTES as u64;
    let floored_prefix_per_rank = (available_prefix_per_rank / thp) * thp;
    let slab_pool_cluster_bytes = floored_prefix_per_rank
        .checked_mul(req.ranks as u64)
        .ok_or(KvPagingError::Overflow("slab_pool_cluster_bytes"))?;

    let unqualified_warning = if req.hardware_verified {
        None
    } else {
        let w = build_unqualified_work_warning(
            req.spec.family,
            req.tier,
            req.spec.kv_format,
            &req.topology,
            net_logical_tokens,
        );
        warn_unqualified_work(w.area, w.family, &w.cell, w.detail);
        Some(w)
    };

    Ok(RactAdmissionOutcome::Admitted(NetBundleAdmission {
        family: req.spec.family,
        tier: req.tier,
        native_unit_rows: req.spec.native_unit_rows,
        ranks: req.ranks,
        grant_per_rank: req.grant_per_rank,
        prefix_per_rank: req.prefix_per_rank,
        total_vault_per_rank,
        slab_pool_cluster_bytes,
        components,
        scarcest_component: scarcest_name,
        gross_hot_units: req.hot_card_units,
        reserved_hot_units: req.reserved_hot_units,
        net_hot_units,
        net_vault_units,
        net_hot_tokens,
        net_vault_tokens,
        net_logical_tokens,
        unqualified_warning,
    }))
}

fn net_hot_tokens_only(req: &RactPartitionRequest) -> Result<u64, KvPagingError> {
    req.hot_card_units
        .saturating_sub(req.reserved_hot_units)
        .checked_mul(u64::from(req.spec.native_unit_rows))
        .ok_or(KvPagingError::Overflow("net_hot_tokens_only"))
}

/// Automatically computes the largest complete-bundle multi-vault partition that fits inside
/// `grant_per_rank - prefix_per_rank` (respecting THP rounding per vault and per-component
/// `reserved_slots`), then validates against `kv_min_tokens`.
pub fn plan_ract_bundles(req: &RactPartitionRequest) -> Result<RactAdmissionOutcome, KvPagingError> {
    req.spec.validate()?;
    if req.ranks == 0 {
        return Err(KvPagingError::InvalidConfig("ranks must be positive".into()));
    }
    if req.prefix_per_rank > req.grant_per_rank {
        return Ok(RactAdmissionOutcome::DeclinedAndReleased {
            reason: format!(
                "prefix_per_rank ({} B) exceeds observed RACT grant_per_rank ({} B)",
                req.prefix_per_rank, req.grant_per_rank
            ),
            net_logical_tokens: 0,
            kv_min_tokens: req.kv_min_tokens,
        });
    }

    let vault_budget_per_rank = req.grant_per_rank - req.prefix_per_rank;
    let total_cluster_budget = vault_budget_per_rank
        .checked_mul(req.ranks as u64)
        .ok_or(KvPagingError::Overflow("vault_cluster_budget"))?;
    let unit_bytes = req.spec.native_unit_bytes()?;
    if unit_bytes == 0 {
        return Err(KvPagingError::InvalidConfig("zero native unit bytes".into()));
    }

    // Upper bound on net complete units that could possibly fit in `total_cluster_budget`.
    let hi_bound = total_cluster_budget / unit_bytes;

    let fits_net_units = |net_units: u64| -> Result<Option<Vec<u64>>, KvPagingError> {
        let mut slots = Vec::with_capacity(req.spec.components.len());
        let mut per_rank_sum = 0u64;
        for comp in &req.spec.components {
            let needed = net_units
                .checked_mul(comp.slots_per_native_unit)
                .and_then(|s| s.checked_add(comp.reserved_slots))
                .ok_or(KvPagingError::Overflow("vault_gross_slots"))?;
            if needed == 0 {
                // Zero-bundle fallback for a component with zero reserved slots: reserves 0 vault
                // bytes without constructing an invalid empty `KvVaultLayout`.
                slots.push(0);
                continue;
            }
            let Ok(layout) =
                KvVaultLayout::new(needed, comp.group_banks, comp.page, req.ranks)
            else {
                return Ok(None);
            };
            per_rank_sum = match per_rank_sum.checked_add(layout.per_rank_reservation_bytes()) {
                Some(v) => v,
                None => return Ok(None),
            };
            if per_rank_sum > vault_budget_per_rank {
                return Ok(None);
            }
            slots.push(needed);
        }
        Ok(Some(slots))
    };

    // Binary search largest positive `net_units` in `1..=hi_bound` whose exact THP-rounded
    // component reservations fit in `vault_budget_per_rank`.
    // Zero is NOT a valid binary-search sentinel when `reserved_slots == 0` because 0-slot
    // `KvVaultLayout`s are rejected even when `net_units == 1` fits.
    let mut best_slots: Option<Vec<u64>> = None;
    if hi_bound >= 1 {
        let mut lo = 1u64;
        let mut hi = hi_bound;
        while lo <= hi {
            let mid = lo + (hi - lo) / 2;
            if let Some(slots) = fits_net_units(mid)? {
                best_slots = Some(slots);
                match mid.checked_add(1) {
                    Some(next) => lo = next,
                    None => break,
                }
            } else {
                if mid == 1 {
                    break;
                }
                hi = mid - 1;
            }
        }
    }

    // Evaluate any reserve-only (`net_units == 0`) fallback separately when no positive bundle fits.
    if best_slots.is_none() {
        best_slots = fits_net_units(0)?;
    }

    let Some(slots) = best_slots else {
        return Ok(RactAdmissionOutcome::DeclinedAndReleased {
            reason: format!(
                "observed RACT vault budget {} B/rank cannot fit even reserved slots for family '{}'",
                vault_budget_per_rank, req.spec.family
            ),
            net_logical_tokens: net_hot_tokens_only(req)?,
            kv_min_tokens: req.kv_min_tokens,
        });
    };

    evaluate_explicit_vault_bundles(req, &slots)
}

/// Request for §2 Steps 1..4 unified card VRAM reconciliation: observe real RACT grants and
/// recompute net logical capacity BEFORE handing freed card VRAM to `#1520`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertHandoffRequest {
    pub ract: RactPartitionRequest,
    /// Baseline static v10 card KV bytes (before `#1521` frees VRAM for `#1520`).
    pub static_v10_kv_bytes: u64,
    /// Card VRAM bytes per native allocation unit (`64`-tok or `256`-tok unit on card).
    pub card_bytes_per_native_unit: u64,
    /// Minimum active stepping hot units kept on card (must include `reserved_hot_units`).
    pub min_stepping_hot_units: u64,
    /// Maximum VRAM `#1520` experts can absorb from freed card KV.
    pub max_expert_handoff_bytes: u64,
    /// Total unallocated card VRAM remaining AFTER Step 2 reserves `step2_hot_card_bytes` and
    /// Step 3 hands `handed_to_experts_bytes` to `#1520`.
    ///
    /// Because this is the measured post-`#1520` card residual, it already includes any freed KV
    /// bytes that `#1520` did not absorb (when `max_expert_handoff_bytes` binds) plus any other
    /// unallocated card slack. Step 4 expands `sparse-kv/hot-pool` strictly from this value.
    pub residual_vram_after_experts_bytes: u64,
}

/// Result of §2 Steps 1..4 reconciliation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExpertHandoffResult {
    Reconciled {
        admission: NetBundleAdmission,
        /// Card KV bytes reserved in Step 2 before `#1520`.
        step2_hot_card_bytes: u64,
        /// Freed card VRAM handed to `#1520` in Step 3 (`<= max_expert_handoff_bytes`).
        handed_to_experts_bytes: u64,
        /// Final hot card units after Step 4 absorbs residual VRAM.
        final_hot_card_units: u64,
        /// Final net logical tokens (`final_net_hot_tokens + net_vault_tokens`).
        final_net_logical_tokens: u64,
    },
    DeclinedAndReleased {
        reason: String,
        net_logical_tokens: u64,
        kv_min_tokens: u64,
    },
}

/// Executes §2 Steps 1..4 strictly in order:
/// 1. Fixed backbone/mandatory pins/staging already deducted before `static_v10_kv_bytes`.
/// 2. Observe real RACT grant (`req.ract.grant_per_rank`) and compute net vault capacity.
///    Size `sparse-kv/hot-pool` to satisfy BOTH `min_stepping_hot_units` AND
///    `net_hot_tokens + net_vault_tokens >= kv_min_tokens` (shrinking `#1520` handoff if a reduced
///    RACT grant lowered `net_vault_tokens`, or declining fail-closed if even full static v10 KV
///    cannot meet `kv_min_tokens`).
/// 3. Hand freed card VRAM (`static_v10_kv_bytes - step2_hot_card_bytes`, capped by
///    `max_expert_handoff_bytes`) to `#1520`.
/// 4. Expand `sparse-kv/hot-pool` upward with any residual VRAM left after `#1520` completes so
///    zero card VRAM sits idle.
pub fn reconcile_ract_then_handoff_to_experts(
    req: &ExpertHandoffRequest,
) -> Result<ExpertHandoffResult, KvPagingError> {
    if req.card_bytes_per_native_unit == 0 {
        return Err(KvPagingError::InvalidConfig(
            "card_bytes_per_native_unit must be positive".into(),
        ));
    }
    let max_static_hot_units = req.static_v10_kv_bytes / req.card_bytes_per_native_unit;
    if req.min_stepping_hot_units > max_static_hot_units {
        return Ok(ExpertHandoffResult::DeclinedAndReleased {
            reason: format!(
                "min_stepping_hot_units ({}) exceeds static v10 card units ({})",
                req.min_stepping_hot_units, max_static_hot_units
            ),
            net_logical_tokens: 0,
            kv_min_tokens: req.ract.kv_min_tokens,
        });
    }

    // Probe actual RACT vault capacity first using a zero-min check so we observe `net_vault_units`
    // before choosing the Step 2 hot-pool size.
    let probe_req = RactPartitionRequest {
        hot_card_units: max_static_hot_units,
        kv_min_tokens: 0,
        hardware_verified: true, // defer warning emission to finalized admission
        ..req.ract.clone()
    };
    let vault_probe = match plan_ract_bundles(&probe_req)? {
        RactAdmissionOutcome::Admitted(plan) => plan,
        RactAdmissionOutcome::DeclinedAndReleased {
            reason,
            net_logical_tokens,
            ..
        } => {
            return Ok(ExpertHandoffResult::DeclinedAndReleased {
                reason,
                net_logical_tokens,
                kv_min_tokens: req.ract.kv_min_tokens,
            });
        }
    };

    let unit_rows = u64::from(req.ract.spec.native_unit_rows);
    let min_required_net_units = req.ract.kv_min_tokens.div_ceil(unit_rows);
    let target_net_units = req.ract.kv_target_tokens.div_ceil(unit_rows);

    // Hot units required to guarantee `net_hot + net_vault >= kv_min_tokens`.
    let needed_net_hot_for_min = min_required_net_units.saturating_sub(vault_probe.net_vault_units);
    let needed_gross_hot_for_min = needed_net_hot_for_min
        .checked_add(req.ract.reserved_hot_units)
        .ok_or(KvPagingError::Overflow("needed_gross_hot_for_min"))?;

    // Hot units desired for target capacity (`kv_target_tokens`) while keeping at least
    // `min_stepping_hot_units` (and `reserved_hot_units`).
    let needed_net_hot_for_target = target_net_units.saturating_sub(vault_probe.net_vault_units);
    let needed_gross_hot_for_target = needed_net_hot_for_target
        .checked_add(req.ract.reserved_hot_units)
        .ok_or(KvPagingError::Overflow("needed_gross_hot_for_target"))?;

    let floor_hot_units = req
        .min_stepping_hot_units
        .max(req.ract.reserved_hot_units)
        .max(needed_gross_hot_for_min);

    if floor_hot_units > max_static_hot_units {
        let max_net_hot_tokens = max_static_hot_units
            .saturating_sub(req.ract.reserved_hot_units)
            .checked_mul(unit_rows)
            .ok_or(KvPagingError::Overflow("max_net_hot_tokens"))?;
        let total = max_net_hot_tokens
            .checked_add(vault_probe.net_vault_tokens)
            .ok_or(KvPagingError::Overflow("max_net_logical_tokens"))?;
        return Ok(ExpertHandoffResult::DeclinedAndReleased {
            reason: format!(
                "even full static v10 card KV ({max_static_hot_units} units) + reduced RACT vault ({} units) yields {total} net tokens < KV_MIN_TOKENS={}",
                vault_probe.net_vault_units, req.ract.kv_min_tokens
            ),
            net_logical_tokens: total,
            kv_min_tokens: req.ract.kv_min_tokens,
        });
    }

    // Step 2: Choose hot-pool size balancing target capacity against freeing VRAM for `#1520`.
    let step2_hot_units = floor_hot_units
        .max(needed_gross_hot_for_target)
        .min(max_static_hot_units);
    let step2_hot_card_bytes = step2_hot_units
        .checked_mul(req.card_bytes_per_native_unit)
        .ok_or(KvPagingError::Overflow("step2_hot_card_bytes"))?;

    // Step 3: Hand freed card VRAM (relative to static v10 KV) directly to `#1520`.
    let freed_bytes = req.static_v10_kv_bytes.saturating_sub(step2_hot_card_bytes);
    let handed_to_experts_bytes = freed_bytes.min(req.max_expert_handoff_bytes);

    // Step 4: Expand `sparse-kv/hot-pool` upward using the measured post-`#1520` residual VRAM
    // directly (`residual_vram_after_experts_bytes` already includes any freed KV bytes `#1520`
    // did not absorb, so never double-count `freed_bytes - handed_to_experts_bytes`).
    let extra_hot_units = req.residual_vram_after_experts_bytes / req.card_bytes_per_native_unit;
    let final_hot_card_units = step2_hot_units
        .checked_add(extra_hot_units)
        .ok_or(KvPagingError::Overflow("final_hot_card_units"))?;

    let final_req = RactPartitionRequest {
        hot_card_units: final_hot_card_units,
        ..req.ract.clone()
    };
    match plan_ract_bundles(&final_req)? {
        RactAdmissionOutcome::Admitted(admission) => {
            let final_net_logical_tokens = admission.net_logical_tokens;
            Ok(ExpertHandoffResult::Reconciled {
                admission,
                step2_hot_card_bytes,
                handed_to_experts_bytes,
                final_hot_card_units,
                final_net_logical_tokens,
            })
        }
        RactAdmissionOutcome::DeclinedAndReleased {
            reason,
            net_logical_tokens,
            kv_min_tokens,
        } => Ok(ExpertHandoffResult::DeclinedAndReleased {
            reason,
            net_logical_tokens,
            kv_min_tokens,
        }),
    }
}
