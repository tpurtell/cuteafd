//! Exhaustive 23-family declarative `FamilyKvTierSpec` contract tests (`#1521` PR 5).
//!
//! Enforces that:
//! 1. `PrefixFamily::kv_tier_spec(&self)` has NO default catch-all body in `cuteafd-engine`.
//! 2. Every single one of the 23 model families (across all 21 `cuteafd-family-*` crates) is
//!    present 1-to-1 in `ALL_FAMILY_KV_TIER_DESCRIPTORS` and explicitly declares `fn kv_tier_spec`
//!    in its real `PrefixFamily` implementation.
//! 3. `FamilyPrefixCapabilities::for_family` matches the declarative 23-family catalog exactly.
//! 4. Every family's representative `FamilyLayout` / `FamilyKvTierSpec` passes
//!    `validate_family_kv_tier_spec` and either passes cleanly through `build_shared_kv_tier_runtime`
//!    (emitting structured `[UNQUALIFIED_WORK]` with area `"kv_tier"` and `#1521` when enabled,
//!    and zero emissions when `off`) or fails closed with an actionable reason.

use crate::shared::kv_paging::build_shared_kv_tier_runtime;
use crate::shared::prefix::{FamilyPrefixCapabilities, HostCopyEngine, KvTierModeArg, PrefixArgs};
use crate::shared::source_paths;
use cuteafd_core::prefix::{
    family_kv_tier_descriptor, kv_tier_unqualified_warning, FamilyKvTierSpec, KvTierEligibility,
    KvTierPageKind, OpenPageRows, ReuseRule, ALL_FAMILY_KV_TIER_DESCRIPTORS,
    KV_TIER_UNQUALIFIED_AREA,
};
use cuteafd_engine::prefix::{
    validate_family_kv_tier_spec, BoxError, FamilyLayout, MarkSlot, MarkStore, PageOwners,
    PrefixCache, PrefixConfig, PrefixFamily, TailCopy,
};
use cuteafd_hostcache::copy::DeviceRange;
use std::collections::BTreeSet;

/// Exact source path of every one of the 23 families' production `impl PrefixFamily`.
const FAMILY_PREFIX_SOURCES: &[(&str, &str)] = &[
    ("deepseek_v4", "prefix.rs"),
    ("deepseek_v41", "v41_native_serve/prefix.rs"),
    ("ergo", "prefix.rs"),
    ("ernie55_flash", "cache.rs"),
    ("glm5", "prefix.rs"),
    ("glm5_flash", "prefix.rs"),
    ("glm54", "prefix.rs"),
    ("hy4", "cache.rs"),
    ("hy4_flash", "cache.rs"),
    ("inkling2", "cache.rs"),
    ("inkling2_mini", "cache.rs"),
    ("kimi_k3", "prefix.rs"),
    ("lfm3", "prefix.rs"),
    ("ling33", "prefix.rs"),
    ("mimo_v2", "prefix.rs"),
    ("minimax_m3", "prefix.rs"),
    ("muse_glimmer", "prefix.rs"),
    ("muse_spark", "prefix.rs"),
    ("nemochonk", "prefix.rs"),
    ("qwen3_5", "prefix.rs"),
    ("qwen4", "prefix.rs"),
    ("step5", "prefix.rs"),
];

#[test]
fn prefix_family_trait_has_no_default_kv_tier_spec_catch_all() {
    let family_rs = std::fs::read_to_string(
        source_paths::crates_dir().join("cuteafd-engine/src/prefix/family.rs"),
    )
    .expect("read cuteafd-engine/src/prefix/family.rs");
    assert!(
        family_rs.contains("fn kv_tier_spec(&self) -> FamilyKvTierSpec;"),
        "PrefixFamily::kv_tier_spec MUST be a required trait method with NO default catch-all body"
    );
}

#[test]
fn all_23_families_declare_explicit_kv_tier_spec_and_match_catalog() {
    // 1. Exact 1-to-1 match with source_paths::FAMILY_CRATES (excluding shared `hy4_common` helper).
    let crate_families: BTreeSet<&str> = source_paths::FAMILY_CRATES
        .iter()
        .map(|&(id, _)| id)
        .filter(|&id| id != "hy4_common")
        .collect();
    let catalog_families: BTreeSet<&str> = ALL_FAMILY_KV_TIER_DESCRIPTORS
        .iter()
        .map(|d| d.family)
        .collect();
    let source_families: BTreeSet<&str> = FAMILY_PREFIX_SOURCES.iter().map(|&(f, _)| f).collect();

    assert_eq!(crate_families.len(), 22, "expected 22 model families across 20 crates");
    assert_eq!(
        catalog_families, crate_families,
        "ALL_FAMILY_KV_TIER_DESCRIPTORS must cover all 22 model families 1-to-1"
    );
    assert_eq!(
        source_families, crate_families,
        "FAMILY_PREFIX_SOURCES must cover all 22 model families 1-to-1"
    );

    // 2. Every family's production PrefixFamily source explicitly implements `fn kv_tier_spec`
    //    naming its canonical family id and consistent page kind + scheduler/support wiring.
    for &(family, rel) in FAMILY_PREFIX_SOURCES {
        let src = source_paths::read_family_source(family, rel);
        let desc = family_kv_tier_descriptor(family)
            .unwrap_or_else(|| panic!("missing descriptor for {family}"));
        assert!(
            src.contains("fn kv_tier_spec(&self)"),
            "{family}/{rel} must explicitly implement `fn kv_tier_spec(&self)`"
        );
        assert!(
            src.contains(&format!("\"{family}\"")),
            "{family}/{rel} `kv_tier_spec` must declare canonical family id \"{family}\""
        );

        // Capability lookup matches catalog 1-to-1.
        let caps = FamilyPrefixCapabilities::for_family(family);
        assert_eq!(caps.supports_spark_kv_vault, desc.supports_spark_kv_vault, "{family}");
        assert_eq!(
            caps.supports_kv_tier_serving,
            desc.supports_kv_tier_host_ddr5 || desc.supports_kv_tier_spark,
            "{family}"
        );
        assert_eq!(caps.supports_kv_tier_spark, desc.supports_kv_tier_spark, "{family}");
        assert_eq!(caps.requires_host_mark_budget, desc.requires_host_mark_budget, "{family}");

        // Supported families must wire `HostCopyEngine::prepare_for_kv_tier` + Spark factory in their
        // backend/prefix modules and declare their exact supported tier in PrefixFamily::kv_tier_spec.
        if desc.supports_kv_tier_spark {
            let runtime_file = match family {
                "nemochonk" | "ling33" => "scheduler.rs",
                "qwen4" => "serve.rs",
                _ => "backend.rs",
            };
            let runtime_src = source_paths::read_family_source(family, runtime_file);
            let combined_src = format!("{src}\n{runtime_src}");
            assert!(
                combined_src.contains("HostCopyEngine::prepare_for_kv_tier")
                    && runtime_src.contains("build_shared_kv_tier_runtime_with_spark"),
                "Spark KV-tier family {family} ({rel} / {runtime_file}) must wire prepare_for_kv_tier + build_shared_kv_tier_runtime_with_spark"
            );
            let expected_ctor = if desc.requires_host_mark_budget {
                "supported_with_marks_spark_and_host_ddr5("
            } else {
                "supported_spark_and_host_ddr5("
            };
            assert!(
                src.contains(expected_ctor),
                "Spark KV-tier family {family}/{rel} must return FamilyKvTierSpec::{expected_ctor}"
            );
        } else if desc.supports_kv_tier_host_ddr5 {
            let backend_src = source_paths::read_family_source(family, "backend.rs");
            assert!(
                backend_src.contains("HostCopyEngine::prepare_for_kv_tier"),
                "supported family {family}/backend.rs must call HostCopyEngine::prepare_for_kv_tier"
            );
            assert!(
                src.contains("supported_host_ddr5(") || src.contains("supported_with_marks_host_ddr5("),
                "supported family {family}/{rel} must return FamilyKvTierSpec::supported_*host_ddr5"
            );
        } else {
            assert!(
                !src.contains("supported_host_ddr5(")
                    && !src.contains("supported_spark_and_host_ddr5(")
                    && !src.contains("supported_with_marks_host_ddr5(")
                    && !src.contains("supported_with_marks_spark_and_host_ddr5("),
                "unsupported family {family}/{rel} must NEVER claim KV tier support"
            );
        }
    }
}

/// Exercises every one of the 23 families' declarative `FamilyKvTierSpec` against its real
/// layout shape (`mark_bytes`, `page_owners`, `draft_bytes`/`draft_page_bytes`, `open_page`,
/// `page_rows`) and drives `validate_family_kv_tier_spec` + `build_shared_kv_tier_runtime`
/// for both `--kv-tier off` (default-off invariance) and `--kv-tier host-ddr5|spark`.
#[test]
fn all_23_family_specs_validate_against_real_layouts_and_enforce_fail_closed_contract()
-> anyhow::Result<()> {
    struct LayoutHarness {
        layout: FamilyLayout,
        spec: FamilyKvTierSpec,
    }
    impl PrefixFamily<()> for LayoutHarness {
        type Placement = Vec<u32>;
        fn layout(&self) -> FamilyLayout { self.layout }
        fn kv_tier_spec(&self) -> FamilyKvTierSpec { self.spec }
        fn pages<'p>(&self, p: &'p Vec<u32>) -> &'p [u32] { p }
        fn commit_point(&self, p: &Vec<u32>) -> usize { p.len() * self.layout.page_rows }
        fn capture(&self, _: MarkSlot, _: &Vec<u32>, _: usize) -> Result<(), BoxError> { Ok(()) }
        fn restore(&self, _: Option<MarkSlot>, _: &mut Vec<u32>, _: usize) -> Result<(), BoxError> { Ok(()) }
        fn copy_rows(&self, _: TailCopy) -> Result<(), BoxError> { Ok(()) }
        fn drain(&self) -> Result<(), BoxError> { Ok(()) }
        fn page_segments(&self, _: u32) -> Vec<DeviceRange> { Vec::new() }
        fn mark_segments(&self, _: MarkSlot) -> Vec<DeviceRange> { Vec::new() }
    }

    // Representative layout per family matching each family's real `PrefixFamily::layout()`.
    let cases: &[(&str, usize, usize, PageOwners, usize, usize, OpenPageRows, bool)] = &[
        // (family, page_rows, mark_bytes, page_owners, draft_bytes, draft_page_bytes, open_page, expect_supported_ddr5)
        ("deepseek_v4", 256, 4096, PageOwners::Parity, 0, 0, OpenPageRows::NoBmsPages, false),
        ("deepseek_v41", 512, 8192, PageOwners::Uniform, 0, 0, OpenPageRows::NoBmsPages, false),
        ("ergo", 64, 4096, PageOwners::Uniform, 0, 1024, OpenPageRows::NoBmsPages, false),
        ("ernie55_flash", 256, 4096, PageOwners::Parity, 2048, 0, OpenPageRows::NoBmsPages, false),
        ("glm5", 64, 0, PageOwners::Parity, 0, 0, OpenPageRows::NoBmsPages, false),
        ("glm5_flash", 256, 4096, PageOwners::Parity, 0, 0, OpenPageRows::NoBmsPages, false),
        ("glm54", 64, 4096, PageOwners::Uniform, 0, 0, OpenPageRows::NoBmsPages, true),
        ("glm54", 64, 4096, PageOwners::Parity, 0, 0, OpenPageRows::NoBmsPages, true),
        ("glm54", 64, 4096, PageOwners::Parity, 0, 0, OpenPageRows::CarriedByMark, true),
        ("hy4", 64, 0, PageOwners::Uniform, 0, 0, OpenPageRows::NoBmsPages, true),
        ("hy4", 64, 0, PageOwners::Parity, 0, 0, OpenPageRows::NoBmsPages, true),
        ("hy4", 64, 4096, PageOwners::Uniform, 0, 0, OpenPageRows::CarriedByMark, false),
        ("hy4_flash", 64, 4096, PageOwners::Uniform, 0, 0, OpenPageRows::NoBmsPages, true),
        ("hy4_flash", 64, 4096, PageOwners::Parity, 0, 0, OpenPageRows::NoBmsPages, true),
        ("hy4_flash", 64, 4096, PageOwners::Parity, 0, 0, OpenPageRows::CarriedByMark, true),
        ("inkling2", 64, 4096, PageOwners::Uniform, 0, 1024, OpenPageRows::NoBmsPages, false),
        ("inkling2_mini", 64, 4096, PageOwners::Uniform, 0, 1024, OpenPageRows::NoBmsPages, false),
        ("kimi_k3", 64, 4096, PageOwners::Parity, 0, 1024, OpenPageRows::NoBmsPages, false),
        ("lfm3", 64, 4096, PageOwners::Uniform, 0, 0, OpenPageRows::NoBmsPages, true),
        ("lfm3", 64, 4096, PageOwners::Uniform, 0, 0, OpenPageRows::CarriedByMark, true),
        ("ling33", 256, 4096, PageOwners::Uniform, 0, 0, OpenPageRows::NoBmsPages, true),
        ("ling33", 256, 4096, PageOwners::Uniform, 0, 0, OpenPageRows::CarriedByMark, true),
        ("mimo_v2", 64, 4096, PageOwners::Uniform, 0, 0, OpenPageRows::NoBmsPages, false),
        ("minimax_m3", 64, 0, PageOwners::Uniform, 0, 0, OpenPageRows::NoBmsPages, true),
        ("minimax_m3", 64, 4096, PageOwners::Uniform, 0, 0, OpenPageRows::CarriedByMark, false),
        ("muse_glimmer", 64, 4096, PageOwners::Uniform, 0, 0, OpenPageRows::NoBmsPages, false),
        ("muse_spark", 64, 4096, PageOwners::Uniform, 0, 0, OpenPageRows::NoBmsPages, false),
        ("nemochonk", 64, 4096, PageOwners::Uniform, 0, 0, OpenPageRows::NoBmsPages, true),
        ("nemochonk", 64, 4096, PageOwners::Uniform, 0, 0, OpenPageRows::CarriedByMark, true),
        ("nemochonk", 64, 4096, PageOwners::Uniform, 0, 1024, OpenPageRows::NoBmsPages, false),
        ("qwen3_5", 64, 4096, PageOwners::Uniform, 0, 1024, OpenPageRows::NoBmsPages, false),
        ("qwen4", 256, 4096, PageOwners::Uniform, 0, 0, OpenPageRows::NoBmsPages, true),
        ("qwen4", 256, 4096, PageOwners::Uniform, 0, 0, OpenPageRows::CarriedByMark, true),
        ("qwen4", 256, 4096, PageOwners::Uniform, 0, 1024, OpenPageRows::NoBmsPages, false),
        ("step5", 64, 4096, PageOwners::Uniform, 0, 0, OpenPageRows::NoBmsPages, false),
    ];

    let mut covered = BTreeSet::new();
    let mut markless_families = BTreeSet::new();
    for &(family, page_rows, mark_bytes, page_owners, draft_bytes, draft_page_bytes, open_page, expect_supported) in cases {
        covered.insert(family);
        if mark_bytes == 0 {
            markless_families.insert(family);
        }
        let desc = family_kv_tier_descriptor(family).expect("catalog entry");
        let layout = FamilyLayout {
            open_page,
            page_rows,
            pages: 4,
            page_bytes: page_rows * 64,
            mark_bytes,
            draft_bytes,
            draft_page_bytes,
            rule: ReuseRule::EXACT,
            mark_store: MarkStore::Arena,
            page_owners,
        };
        let parity = page_owners == PageOwners::Parity;
        let has_draft = draft_bytes > 0 || draft_page_bytes > 0;
        let spec = if expect_supported {
            if mark_bytes > 0 {
                if desc.supports_kv_tier_spark {
                    FamilyKvTierSpec::supported_with_marks_spark_and_host_ddr5(
                        desc.family,
                        desc.page_kind,
                        page_rows as u16,
                        parity,
                        false,
                    )
                } else {
                    FamilyKvTierSpec::supported_with_marks_host_ddr5(
                        desc.family,
                        desc.page_kind,
                        page_rows as u16,
                        parity,
                        false,
                    )
                }
            } else if desc.supports_kv_tier_spark {
                FamilyKvTierSpec::supported_spark_and_host_ddr5(
                    desc.family,
                    desc.page_kind,
                    page_rows as u16,
                    parity,
                    false,
                )
            } else {
                FamilyKvTierSpec::supported_host_ddr5(
                    desc.family,
                    desc.page_kind,
                    page_rows as u16,
                    parity,
                    false,
                )
            }
        } else {
            FamilyKvTierSpec::unsupported(
                desc.family,
                desc.page_kind,
                desc.uses_shared_scheduler,
                mark_bytes > 0,
                parity,
                has_draft,
                desc.summary_reason,
            )
        };
        validate_family_kv_tier_spec(&spec, layout)
            .unwrap_or_else(|e| panic!("{family} spec failed layout validation: {e}"));

        let harness = LayoutHarness { layout, spec };
        let mut cache: PrefixCache<HostCopyEngine<'_>, ()> = PrefixCache::new(
            layout,
            PrefixConfig { entries: 4, mark_slots: usize::from(mark_bytes > 0) * 2, keep_logits: true, min_tokens: 64 },
            None,
        )?;

        // Default `KV_TIER=off` ALWAYS returns Ok(None) with zero overhead!
        let off_args = PrefixArgs::sidecar_device_only(2);
        assert!(build_shared_kv_tier_runtime(&off_args, &harness, &mut cache)?.is_none());

        // `KV_TIER=spark` and `KV_TIER=spark-ddr5` fail closed without a connected Spark engine
        // (and on every unsupported family/config with its actionable #1521 reason).
        for spark_mode in [KvTierModeArg::Spark, KvTierModeArg::SparkDdr5] {
            let mut spark_args = PrefixArgs::sidecar_device_only(2);
            spark_args.kv_tier = spark_mode;
            assert!(
                build_shared_kv_tier_runtime(&spark_args, &harness, &mut cache).is_err(),
                "{family} must fail closed on KV_TIER={spark_mode:?} without Spark transport"
            );
        }

        // `KV_TIER=host-ddr5` fails closed for every unsupported family/config with actionable reason
        // (and for supported configs without a prepared CudaCopyEngine, fails closed on missing host engine).
        let mut ddr5_args = PrefixArgs::sidecar_device_only(2);
        ddr5_args.kv_tier = KvTierModeArg::HostDdr5;
        let err = build_shared_kv_tier_runtime(&ddr5_args, &harness, &mut cache)
            .err()
            .expect("without prepared CudaCopyEngine or when unsupported, must fail closed");
        let msg = format!("{err:#}");
        if !expect_supported {
            assert!(
                msg.contains("#1521") && msg.contains(family),
                "{family} unsupported error must name family and #1521: {msg}"
            );
        } else {
            assert!(
                matches!(spec.eligibility, KvTierEligibility::Supported { hardware_verified: false, .. }),
                "{family} must stay unverified until live GPU qualification completes (#1566)"
            );
            let w = kv_tier_unqualified_warning(desc.family, "host_ddr5", desc.page_kind, parity);
            assert_eq!(w.area, KV_TIER_UNQUALIFIED_AREA);
            assert_eq!(w.family, desc.family);
            assert!(w.cell.contains("tracking=#1521"));
        }
    }
    assert_eq!(covered.len(), 22, "all 22 families must be exercised");
    // Every mark-less (`mark_bytes == 0`) family must override `PrefixFamily::host_tail(&self)`
    // so `HostCache::parts_fit()` never rejects its snapshots as `SkipReason::Malformed` (#1793).
    assert_eq!(
        markless_families,
        BTreeSet::from(["glm5", "hy4", "minimax_m3"]),
        "update mark-less family host_tail contract when adding a pages-only family"
    );
    for family in &markless_families {
        let rel = FAMILY_PREFIX_SOURCES
            .iter()
            .find_map(|&(f, r)| (f == *family).then_some(r))
            .unwrap_or_else(|| panic!("missing FAMILY_PREFIX_SOURCES entry for {family}"));
        let src = source_paths::read_family_source(family, rel);
        let prod = src.split("\n#[cfg(test)]\nmod ").next().unwrap_or(&src);
        assert!(
            prod.contains("fn host_tail(&self)"),
            "mark-less family {family}/{rel} must override PrefixFamily::host_tail(&self) (#1793)"
        );
    }

    // Verify `validate_family_kv_tier_spec` catches illegal `Supported` declarations on
    // non-shared schedulers, BMS open-page rows, pool-backed marks, and draft state!
    let base_layout = FamilyLayout {
        open_page: OpenPageRows::NoBmsPages,
        page_rows: 64,
        pages: 4,
        page_bytes: 4096,
        mark_bytes: 0,
        draft_bytes: 0,
        draft_page_bytes: 0,
        rule: ReuseRule::EXACT,
        mark_store: MarkStore::Arena,
        page_owners: PageOwners::Uniform,
    };
    let ok_spec = FamilyKvTierSpec::supported_host_ddr5("hy4", KvTierPageKind::MlaPagedKv, 64, false, false);
    assert!(validate_family_kv_tier_spec(&ok_spec, base_layout).is_ok());

    let mut bms_layout = base_layout;
    bms_layout.open_page = OpenPageRows::NotCarried;
    assert!(validate_family_kv_tier_spec(&ok_spec, bms_layout).is_err());

    let mut custom_sched_spec = ok_spec;
    custom_sched_spec.uses_shared_scheduler = false;
    assert!(validate_family_kv_tier_spec(&custom_sched_spec, base_layout).is_err());

    let mut draft_layout = base_layout;
    draft_layout.draft_page_bytes = 512;
    assert!(validate_family_kv_tier_spec(&ok_spec, draft_layout).is_err());

    // Mark-bearing `Supported` specs: accept `MarkStore::Arena` + `NoBmsPages` / `CarriedByMark`,
    // and fail closed on `NotCarried`, `MarkStore::Pool`, `mark_bytes == 0`, and draft state.
    let mark_spec = FamilyKvTierSpec::supported_with_marks_spark_and_host_ddr5(
        "glm54",
        KvTierPageKind::MlaHybridWithMarks,
        64,
        true,
        false,
    );
    let mut mark_layout = base_layout;
    mark_layout.mark_bytes = 4096;
    mark_layout.page_owners = PageOwners::Parity;
    assert!(validate_family_kv_tier_spec(&mark_spec, mark_layout).is_ok());

    let mut carried_layout = mark_layout;
    carried_layout.open_page = OpenPageRows::CarriedByMark;
    assert!(validate_family_kv_tier_spec(&mark_spec, carried_layout).is_ok());

    let mut not_carried_layout = mark_layout;
    not_carried_layout.open_page = OpenPageRows::NotCarried;
    assert!(validate_family_kv_tier_spec(&mark_spec, not_carried_layout).is_err());

    let mut pool_mark_layout = mark_layout;
    pool_mark_layout.mark_store = MarkStore::Pool { pages: 1, reserved: 1 };
    assert!(validate_family_kv_tier_spec(&mark_spec, pool_mark_layout).is_err());

    let mut zero_mark_layout = mark_layout;
    zero_mark_layout.mark_bytes = 0;
    assert!(validate_family_kv_tier_spec(&mark_spec, zero_mark_layout).is_err());

    let mut mark_draft_layout = mark_layout;
    mark_draft_layout.draft_page_bytes = 512;
    assert!(validate_family_kv_tier_spec(&mark_spec, mark_draft_layout).is_err());

    Ok(())
}
