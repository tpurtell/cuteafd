//! Initialize only installed code; keep owners alive through execution teardown.
use cuteafd_loader_placement::plan::checkpoint::Exlr8Codec;
use super::*;
use crate::shared::experts::{
    exl3::{execution::{Exl3Epilogue, Exl3InputFormat, Exl3Modules}, worker::Exl3Worker},
    fp8::{self, Fp8Modules},
    ling_banks::{self, Fp8Bank, LingBankStore},
};
use cuteafd_loader_ling3::{
    families::ling3::routed::{LingRoutedFormat, LingRoutedRole},
    plan::experts::ling::{LingRankBanks, LingRoutedCatalog},
};

/// Validated FITQ 2.0 Spark rank staging plan built once during module warmup,
/// borrowed to validate per-capacity residencies, and handed directly into
/// [`super::backend::load_fitq2`] for weight mounting (avoiding a second manifest
/// indexing and staging pass).
pub(super) struct Fitq2PreparedRank {
    /// The deployment's full ordered list of expert packages (`ExpertPackage::check_process` validated).
    pub packages: Vec<cuteafd_core::ExpertPackage>,
    pub exports: crate::shared::experts::exl3::execution::Exl3Exports,
    pub staged_layers: Vec<(usize, cuteafd_loader_placement::formats::fitq2::RoutedLayerStaging)>,
    pub rank_plan: crate::shared::memory::push_exl3::Fitq2RankPlan,
}

pub(super) enum WarmModules<'a> {
    Native { _kernels: Vec<cuteafd_ffi::V41ExpertKernel<'a>> },
    Exl3(Exl3Programs<'a>),
    Fitq2 {
        /// Warmed capacity modules per active package (in `packages` order) for the first execution slot.
        modules: Option<Vec<Vec<Exl3Modules<'a>>>>,
        /// The deployment's full list of expert packages this rank was admitted with.
        packages: Vec<cuteafd_core::ExpertPackage>,
        prepared: Option<Fitq2PreparedRank>,
    },
    ErgoExl3(&'a cuteafd_ffi::programs::Programs<'a>),
    ErgoMxfp4(&'a cuteafd_ffi::programs::Programs<'a>),
    Fp8(Option<Vec<Fp8Group>>),
    Pmul1x(&'a cuteafd_ffi::programs::Programs<'a>),
    Exlr8(&'a cuteafd_ffi::programs::Programs<'a>),
    /// Qwen4 MoE warms nothing: its rank programs bind from the linked role table.
    Qwen4Moe(&'a cuteafd_ffi::programs::Programs<'a>),
}

/// A capacity ladder hands its warmed modules to the first execution slot.
/// Class banks retain their authenticated modules across all slots.
pub(super) enum Exl3Programs<'a> {
    Ladder(Option<Vec<Exl3Modules<'a>>>),
    Banks(Exl3ClassBanks<'a>),
}

pub(super) struct Exl3ClassBanks<'a> {
    store: LingBankStore,
    banks: LingRankBanks,
    modules: super::super::exl3::worker::BankModules<'a>,
}

impl<'a> Exl3ClassBanks<'a> {
    pub(super) fn device_bytes(&self, world: usize, compiled: u32) -> Result<usize> {
        Ok(Exl3Worker::plan_banks(&self.banks, &self.store, world, compiled)?.budget)
    }

    pub(super) fn worker(
        &self,
        library: &'a NativeLibrary,
        weights: std::rc::Rc<Vec<super::super::exl3::Exl3Weights<'a>>>,
        rows: usize,
        compiled: u32,
        available: usize,
    ) -> Result<Exl3Worker<'a>> {
        Exl3Worker::with_banks(library, weights, &self.banks, &self.store, rows, compiled, available, &self.modules)
    }

    fn load(library: &'a NativeLibrary, config: &NativeExpertServiceConfig, banks: LingRankBanks) -> Result<Self> {
        ensure!(config.exl3_aot_dir.is_none(), "Ling experts load from the role kit beside PROGRAMS.json, not --exl3-aot-dir");
        ensure!(!cuteafd_core::spark_reply::requested().can_compress(), "Ling Spark class banks reply BF16 sums only");
        let format = Exl3Worker::input_format(config.model_admission.as_ref())?;
        ensure!(format == Exl3InputFormat::Bf16, "Ling Spark class banks read BF16 rows only");
        let manifest = config.library.parent().context("native library directory")?.join("../share/PROGRAMS.json");
        let store = LingBankStore::open(&manifest, LingRoutedRole::Spark, &banks)?;
        let modules = Exl3Worker::warm_banks(library, &banks, &store)?;
        tracing::info!(rank = config.rank, banks = ?banks.required(), "Ling Spark class banks warmed");
        Ok(Self { store, banks, modules })
    }
}

/// Code and immutable preflight for one homogeneous native group. The module
/// phase validates every package before warming any of them or loading weights.
pub(super) struct Fp8Group {
    pub tensors: cuteafd_loader_placement::formats::fp8_experts::Fp8ExpertTensors,
    pub layers: Vec<usize>,
    pub directory: std::path::PathBuf,
    pub bf16_directory: Option<std::path::PathBuf>,
    pub slicing: cuteafd_loader_placement::formats::fp8_experts::Slicing,
    pub scratch: usize,
    pub io: usize,
    pub modules: Option<Fp8Modules>,
}

impl Fp8Group {
    /// Authenticated Ling FP8 Spark class banks: one `Fp8Group` per required
    /// `(world, width, activation_class)` bank, verified through the sealed
    /// role kit (`PROGRAMS.json` `ling3_spark`) before any module or weight loads.
    fn plan_ling_spark(
        catalog: &OfficialV41Catalog,
        config: &NativeExpertServiceConfig,
        banks: LingRankBanks,
    ) -> Result<Vec<Self>> {
        ensure!(config.fp8_package.is_none(), "Ling FP8 Spark experts load from the role kit beside PROGRAMS.json, not --fp8-package");
        ensure!(!cuteafd_core::spark_reply::requested().can_compress(), "Ling Spark class banks reply BF16 sums only");
        let manifest = config.library.parent().context("native library directory")?.join("../share/PROGRAMS.json");
        let store = LingBankStore::open(&manifest, LingRoutedRole::Spark, &banks)?;
        let kit = banks.required().iter().map(|&key| store.fp8(key)).collect::<Result<Vec<_>>>()?;
        let directories = kit.iter().map(|bank| bank.directory().to_path_buf()).collect::<Vec<_>>();
        // SAFETY: authenticated kit images; opening reads static ABI without CUDA state.
        let packages = kit.iter().map(|bank| unsafe { Fp8Bank::open(bank) }).collect::<Result<Vec<_>>>()?;
        Self::build_ling_spark_groups(catalog, config, &banks, directories, packages)
    }

    fn build_ling_spark_groups(
        catalog: &OfficialV41Catalog,
        config: &NativeExpertServiceConfig,
        banks: &LingRankBanks,
        directories: Vec<std::path::PathBuf>,
        packages: Vec<Fp8Bank>,
    ) -> Result<Vec<Self>> {
        use cuteafd_core::expert_geometry::LingFixed64;
        use cuteafd_loader_placement::formats::fp8_experts::Slicing;
        let tensors = catalog.fp8().context("Ling FP8 Spark worker requires FP8 expert tensors")?;
        config.spark_world()?;
        let brick = LingFixed64::FP8_CAPACITY;
        let capacity = config.capacity as usize;
        ensure!(
            (1..=brick).contains(&capacity),
            "Ling FP8 Spark class banks serve at most {brick} rows, got {capacity}",
        );
        ling_banks::verify_fp8_banks(
            banks.required(),
            &packages.iter().map(|package| &package.metadata().info).collect::<Vec<_>>(),
            LingRoutedRole::Spark,
        )?;
        let mut by_bank: Vec<Vec<usize>> = vec![Vec::new(); banks.required().len()];
        for (layer, binding) in banks.layers() {
            ensure!(
                binding.slice.world == config.world && binding.slice.rank == config.rank,
                "Ling FP8 Spark bank slice {:?} differs from TP{} rank {}",
                binding.slice, config.world, config.rank
            );
            by_bank[binding.bank_index].push(layer);
        }
        let slicing = Slicing::Blocks(128);
        let mut groups = Vec::with_capacity(packages.len());
        for (((&key, directory), package), layers) in banks.required().iter().zip(directories).zip(packages).zip(by_bank) {
            ensure!(!layers.is_empty(), "unused Ling FP8 Spark class bank {key:?}");
            let info = &package.metadata().info;
            ensure!(
                info.wire_input && !info.nvfp4_input && info.validate_launch_capacity(brick, capacity).is_ok(),
                "Ling FP8 Spark bank {key:?} lacks the fixed m{brick} FP8-K32 wire-input brick",
            );
            let group_tensors = tensors.for_layer(layers[0])?;
            fp8::validate_checkpoint_contract(info, &group_tensors, &layers, config.world, config.rank, slicing)
                .with_context(|| format!("Ling FP8 Spark bank {key:?}"))?;
            // Carry the explicit fixed m64 brick capacity into scratch sizing and worker dispatch
            // so `SiluFp32Once` (`Once0`) and `Post10` both launch the m64 brick with matching scratch.
            let scratch = cuteafd_ffi::fp8_moe::fp8_slot_scratch_bytes(package.metadata().scratch_layout(), brick)?;
            let io = super::backend::native_slot_io_bytes(info, false, capacity)?;
            // SAFETY: authenticated bank code loaded on the current worker device.
            let module = unsafe { package.module()? };
            groups.push(Self {
                tensors: group_tensors,
                layers,
                directory: directory.clone(),
                bf16_directory: None,
                slicing,
                scratch,
                io,
                modules: Some(Fp8Modules::from_sealed(&directory, module, Some(brick))),
            });
        }
        tracing::info!(rank = config.rank, banks = ?banks.required(), brick, "Ling FP8 Spark class banks warmed");
        Ok(groups)
    }

    fn plan(catalog: &OfficialV41Catalog, config: &NativeExpertServiceConfig) -> Result<Vec<Self>> {
        Self::plan_for_family(catalog, config, cuteafd_core::expert_geometry().family())
    }

    fn plan_for_family(
        catalog: &OfficialV41Catalog,
        config: &NativeExpertServiceConfig,
        geometry_family: Option<&'static str>,
    ) -> Result<Vec<Self>> {
        use cuteafd_loader_placement::formats::fp8_experts::ExpertFormat;
        let tensors = catalog.fp8().context("native expert groups require checkpoint tensors")?;
        config.spark_world()?;
        let layers = config.resident_layers(catalog.routed_experts().layers)?;
        let mut groups = Vec::<Self>::new();
        for layer in layers {
            let tensors = tensors.for_layer(layer)?;
            let layers = vec![layer];
            tensors.slice(config.world)?;
            // One checkpoint may need two packages, which the process's geometry cannot tell apart.
            let of_layer = tensors.layer_package_family(layer)?;
            ensure!(of_layer.is_none() || config.fp8_package.is_none(),
                "layer {layer} needs the package fp8-{}; one --fp8-package cannot serve a checkpoint with several", of_layer.unwrap_or_default());
            let geometry_family = of_layer.or(geometry_family);
            let directory = config.fp8_package.clone().unwrap_or_else(||
                fp8::package_directory_for(&config.library, config.world, tensors.format(), geometry_family));
            let (mut directory, slicing) = fp8::exact_layout(&directory, &tensors, config.world, config.rank);
            // Exact NVFP4 ingress: the admitted endpoints carry pre-quantized
            // W4A4 rows, so the worker runs the sibling that skips quantization.
            let nvfp4_wire = config.model_admission.as_ref().is_some_and(|model| !model.endpoints.is_empty()
                && model.endpoints.iter().all(|endpoint| endpoint.ingress == cuteafd_core::SparkIngress::Nvfp4));
            if nvfp4_wire {
                ensure!(tensors.format() == ExpertFormat::Nvfp4, "NVFP4 wire ingress admitted for non-NVFP4 layer {layer}");
                directory = fp8::nvfp4_wire_sibling(&directory).filter(|path| path.is_dir()).with_context(||
                    format!("NVFP4 wire ingress needs the installed {}-nvfp4w sibling", directory.display()))?;
            }
            let family = fp8::package_family(geometry_family, tensors.format());
            let format = fp8::recipe_format(family, tensors.format());
            super::backend::validate_fp8_recipe(&format!("{family}:{format}"), tensors.shape().intermediate,
                config.world, &directory,
                cuteafd_loader_placement::plan::experts_core::spark_serving_recipe(&format!("{family}:{format}"),
                    tensors.shape().intermediate, config.world)?.rank_for_layer(config.rank, layer), slicing,
                tensors.rank_width(config.world, config.rank, slicing)?)?;
            fp8::validate_reply_exports(&directory, tensors.format())?;
            let metadata = fp8::package_metadata(&directory, &tensors, &layers, config.world, config.rank, slicing)?;
            let capacity = config.capacity as usize;
            let mut scratch = cuteafd_ffi::fp8_moe::fp8_slot_scratch_bytes(metadata.scratch_layout(), capacity)?;
            let bf16_directory = metadata.info.wire_input.then(|| fp8::bf16_sibling(&directory))
                .flatten().filter(|path| path.is_dir());
            if let Some(path) = &bf16_directory {
                fp8::validate_reply_exports(path, tensors.format())?;
                let sibling = fp8::package_metadata(path, &tensors, &layers, config.world, config.rank, slicing)?;
                fp8::validate_bf16_package(&metadata.info, &sibling.info, capacity)?;
                scratch = scratch.max(cuteafd_ffi::fp8_moe::fp8_slot_scratch_bytes(sibling.scratch_layout(), capacity)?);
            }
            let io = super::backend::native_slot_io_bytes(&metadata.info, bf16_directory.is_some(), capacity)?;
            if let Some(group) = groups.iter_mut().find(|group| group.directory == directory
                && group.bf16_directory == bf16_directory && group.slicing == slicing
                && group.tensors.format() == tensors.format()
                && group.tensors.activation(group.layers[0]) == tensors.activation(layer)) {
                group.layers.push(layer);
                group.scratch = group.scratch.max(scratch);
            } else {
                groups.push(Self { tensors, layers, directory, bf16_directory, slicing, scratch, io, modules: None });
            }
        }
        Ok(groups)
    }
}

/// Whether this Ergo Spark worker selects the packaged K45 MUL1 grouped EXL3
/// backend (`ERGO_SPARK_EXL3=grouped`, default at TP6) rather than legacy `ergo_exl3_rank`.
pub(super) fn is_ergo_spark_grouped(catalog: &OfficialV41Catalog, world: usize) -> Result<bool> {
    if catalog.routed_experts().geometry()?.family() != Some("ergo") {
        return Ok(false);
    }
    let mode = cuteafd_core::resolve_ergo_spark_exl3_mode(catalog.exl3().is_some(), world)?;
    Ok(catalog.exl3().is_some() && mode == cuteafd_core::ErgoSparkExl3Mode::Grouped)
}

/// Whether `WarmModules::load` binds programs from the image's PROGRAMS.json for
/// this catalog. The worker resolves the table from exactly this answer, so a
/// backend that needs programs can never be handed `None`.
pub(super) fn requires_programs(catalog: &OfficialV41Catalog) -> Result<bool> {
    let ergo = catalog.routed_experts().geometry()?.family() == Some("ergo");
    Ok(catalog.exlr8_codec().is_some()
        || (ergo && catalog.exl3().is_some())
        || super::ergo_mxfp4::is_checkpoint(catalog)?
        || Exl3Epilogue::for_catalog(catalog) == Exl3Epilogue::PartialReplies
        || cuteafd_core::spark_reply::requested().can_compress())
}

impl<'a> WarmModules<'a> {
    pub(super) fn load_fitq2(
        library: &'a NativeLibrary,
        source: &super::Fitq2SparkSource,
        config: &NativeExpertServiceConfig,
        programs: Option<&'a cuteafd_ffi::programs::Programs<'a>>,
    ) -> Result<Self> {
        use crate::shared::experts::exl3::execution::{Exl3Execution, Exl3RowPolicy};
        use cuteafd_core::ExpertPackage;
        use cuteafd_loader_io::Exl3Codebook;
        use cuteafd_loader_placement::V41Exl3Layer;

        if cuteafd_core::spark_reply::requested().can_compress() {
            ensure!(
                source.family != "nemochonk",
                "NemoChonk native FITQ 2.0 Spark ranks reply BF16 sums only"
            );
            let programs =
                programs.context("compressed FITQ 2.0 Spark reply admission requires PROGRAMS.json")?;
            crate::shared::experts::reply::validate_exports(programs, "exl3")?;
        }
        let packages = source.packages(config)?;
        ExpertPackage::check_process(&packages, cuteafd_core::expert_geometry())?;
        let selected_layers = config.resident_layers(source.geometry.layers as usize)?;
        ExpertPackage::check_cover(&packages, &selected_layers)?;
        let exports = config.exl3_exports(Exl3Codebook::FitqF32)?;
        let tile_order = source.validate_packages_and_tile_order(config, &packages, &selected_layers)?;
        let active: Vec<&ExpertPackage> =
            ExpertPackage::held(&packages, &selected_layers).into_iter().map(|(entry, _)| entry).collect();
        for entry in &active {
            Exl3Worker::validate_exports(&entry.package, config.capacity, config.rank, exports)?;
        }
        let (staged_layers, rank_plan) = source.plan_rank_staging(config, tile_order)?;
        {
            let row_policy = Exl3RowPolicy::for_geometry(packages[0].geometry);
            let caps = exports.programs().capacities(row_policy, config.capacity as usize)?;
            let input_format = Exl3Worker::input_format(config.model_admission.as_ref())?;
            let mut modules_by_package = Vec::with_capacity(active.len());
            for entry in &active {
                let entry_residencies: Vec<&_> = rank_plan
                    .residencies
                    .iter()
                    .filter(|r| matches!(r.layer, V41Exl3Layer::Backbone(layer) if entry.layers.contains(&layer)))
                    .collect();
                let mut pkg_modules = Vec::with_capacity(caps.len());
                for &cap in &caps {
                    let cap_dir = exports.directory(&entry.package, cap);
                    Exl3Execution::validate_planned_residencies(&cap_dir, &entry_residencies, entry.geometry)?;
                    // SAFETY: every SM121 Option-C manifest and residency was validated above; no arenas allocated.
                    pkg_modules.push(unsafe { Exl3Modules::load(library, &cap_dir, input_format)? });
                }
                modules_by_package.push(pkg_modules);
            }
            Ok(Self::Fitq2 {
                modules: Some(modules_by_package),
                packages: packages.clone(),
                prepared: Some(Fitq2PreparedRank {
                    packages,
                    exports,
                    staged_layers,
                    rank_plan,
                }),
            })
        }
    }

    pub(super) fn warm_exl3(library: &'a NativeLibrary, directory: &std::path::Path, rows: u32,
        exports: crate::shared::experts::exl3::execution::Exl3Exports, format: Exl3InputFormat) -> Result<Self> {
        let modules = exports.capacities(rows)?
            .into_iter().map(|capacity| {
                // SAFETY: exports were validated above; no arenas or weights are allocated.
                unsafe { Exl3Modules::load(library, &exports.directory(directory, capacity), format) }
            }).collect::<Result<Vec<_>>>()?;
        Ok(Self::Exl3(Exl3Programs::Ladder(Some(modules))))
    }

    pub(super) fn load(library: &'a NativeLibrary, catalog: &OfficialV41Catalog,
        config: &NativeExpertServiceConfig,
        programs: Option<&'a cuteafd_ffi::programs::Programs<'a>>) -> Result<Self> {
        if catalog.exlr8_codec() == Some(Exlr8Codec::Pmul1xF16K1p5) {
            use cuteafd_ffi::pmul1x::{KernelPair, Role, Schedule};
            let model = config.model_admission.as_ref().context("Kimi PMUL1x requires sealed Spark admission")?;
            crate::shared::spark_topology::require_pmul1x_admission(model, cuteafd_core::spark_reply::requested())?;
            let programs = programs.context("Kimi PMUL1x requires installed Spark role programs")?;
            programs.pmul1x_role(Role::Spark)?;
            for schedule in [Schedule::Decode, Schedule::Prefill] {
                KernelPair::bind(programs, Role::Spark, schedule)?;
            }
            if model.executions.prefill.buffered_units > 1 {
                KernelPair::bind(programs, Role::Spark, Schedule::Segments)?;
            }
            return Ok(Self::Pmul1x(programs));
        }
        if catalog.exl3().is_some()
            && catalog.routed_experts().geometry()?.family() == Some("ergo") {
            let programs = programs.context("Ergo requires its source-locked PROGRAMS.json")?;
            let phases = config.ergo_replies()?;
            let wires = [phases.prefill, phases.decode].map(|wire| -> Result<_> {
                Ok((cuteafd_ffi::ergo::PartialFormat::from_reply_format(wire.format.into())?, wire.reference))
            }).into_iter().collect::<Result<Vec<_>>>()?;
            let grouped = is_ergo_spark_grouped(catalog, config.world)?;
            let mode = if grouped { cuteafd_core::ErgoSparkExl3Mode::Grouped } else { cuteafd_core::ErgoSparkExl3Mode::Rank };
            if phases.reference() {
                // The startup derivation's down programs, one per rank width.
                for width in crate::shared::experts::exl3::ergo::widths(config.world)? {
                    cuteafd_ffi::ergo::Exl3Down::load(programs, width, mode)?;
                }
            }
            if grouped {
                for &(format, reference) in &wires {
                    cuteafd_ffi::ergo::Exl3RotPartial::validate_export(programs, format, reference)?;
                }
                let directory = config.exl3_directory(catalog)?;
                let exports = config.exl3_exports(catalog.exl3().context("EXL3 worker needs its catalog")?.codebook())?;
                Exl3Worker::validate_exports(&directory, config.capacity, config.rank, exports)?;
                config.validate_exl3_residency(catalog, &directory)?;
                let modules = exports.capacities(config.capacity)?
                    .into_iter().map(|capacity| {
                        // SAFETY: exports were validated above; no arenas or weights are allocated.
                        unsafe { Exl3Modules::load(library,
                            &exports.directory(&directory, capacity), Exl3Worker::input_format(config.model_admission.as_ref())?) }
                    }).collect::<Result<Vec<_>>>()?;
                return Ok(Self::Exl3(Exl3Programs::Ladder(Some(modules))));
            }
            crate::shared::experts::exl3::ergo::ErgoRank::validate_exports(programs, config.world,
                config.capacity as usize, &wires)?;
            return Ok(Self::ErgoExl3(programs));
        }
        if super::ergo_mxfp4::is_checkpoint(catalog)? {
            let programs = programs.context("Ergo MXFP4 needs its source-locked PROGRAMS.json")?;
            let merged_wave_rows = config
                .model_admission
                .as_ref()
                .and_then(|model| model.executions.owners().find_map(|extent| extent.segment_rows()))
                .map(|rows| rows as usize);
            super::ergo_mxfp4::validate_exports(
                programs,
                config.ergo_replies()?,
                config.world,
                config.capacity as usize,
                merged_wave_rows,
            )?;
            return Ok(Self::ErgoMxfp4(programs));
        }
        let layers = config.resident_layers(catalog.routed_experts().layers)?;
        if let Some(routed) = LingRoutedCatalog::from_catalog(catalog) {
            let banks = routed.spark_banks(config.world, &layers)?.into_iter()
                .nth(config.rank).context("Ling bank table has no such rank")?;
            return match routed.format() {
                LingRoutedFormat::Exl3K45Mul1 => Ok(Self::Exl3(Exl3Programs::Banks(
                    Exl3ClassBanks::load(library, config, banks)?,
                ))),
                LingRoutedFormat::Fp8 => Ok(Self::Fp8(Some(Fp8Group::plan_ling_spark(catalog, config, banks)?))),
            };
        }
        let partial_replies = Exl3Epilogue::for_catalog(catalog) == Exl3Epilogue::PartialReplies;
        if partial_replies {
            let programs = programs.context("partial Spark replies require a program table")?;
            crate::shared::experts::reply::validate_exports(programs, "partial")?;
        } else if cuteafd_core::spark_reply::requested().can_compress() {
            if let Some(tensors) = catalog.fp8() {
                fp8::validate_reply_formats(tensors.format(), cuteafd_core::spark_reply::requested())?;
            }
            let programs = programs.context("compressed Spark reply admission requires a program table")?;
            let kind = if catalog.exlr8_codec() == Some(Exlr8Codec::E4m3V2) {
                if cuteafd_core::expert_geometry().hidden == 4096 { "exlr8_glmf" } else { "exlr8" }
            } else if catalog.fp8().is_some() { "fp8" }
            else if catalog.exl3().is_some() { "exl3" } else { "native" };
            crate::shared::experts::reply::validate_exports(programs, kind)?;
        }
        if catalog.exlr8_codec() == Some(Exlr8Codec::E4m3V2) {
            let programs = programs.context("EXLR8 module owner requires validated programs")?;
            let geometry = catalog.routed_experts().geometry()?;
            let family = cuteafd_ffi::exlr8::KernelFamily::from_geometry(geometry.hidden as usize,
                geometry.intermediate as usize / 128, geometry.topk as usize, geometry.experts as usize)?;
            let decode_rows = (config.capacity as usize)
                .min(cuteafd_core::expert_geometry::EXLR8_EXECUTION_ROWS);
            // Both decode instances are part of every Spark EXLR8 image;
            // validation here precedes any workspace allocation.
            crate::shared::experts::exlr8::Exlr8Execution::decode_compact_workspace_bytes(programs, family,
                decode_rows, 16)?;
            programs.program(family.program(cuteafd_ffi::exlr8::KernelKind::Group), &["ids", "x", "signs_in", "group_expert", "route_slots", "route_group_lane", "group_count", "activation"])?;
            crate::shared::experts::exlr8::Exlr8Execution::decode_grouped_workspace_bytes(programs, family,
                decode_rows, 16)?;
            if config.capacity as usize > cuteafd_core::expert_geometry::EXLR8_EXECUTION_ROWS {
                crate::shared::experts::exlr8::Exlr8Execution::workspace_bytes_with_limit(programs, family,
                    config.capacity as usize, cuteafd_loader_placement::plan::exlr8::residency::ExpertSet::Routed, 16,
                    config.exlr8_prefill_activations)?;
                programs.program(family.program(cuteafd_ffi::exlr8::KernelKind::GroupedGroup), &["ids", "x", "signs_in", "group_expert", "route_slots", "route_group_lane", "group_count", "activation"])?;
            }
            return Ok(Self::Exlr8(programs));
        }
        if catalog.fp8().is_some() {
            ensure!(
                !catalog.per_expert_output_norm() && !cuteafd_core::expert_geometry().partial_replies(),
                "FP8/MXFP4 Spark worker lacks per-expert partial-reply execution; partial replies require EXL3 or a partial-producing MXFP4 epilogue"
            );
            let mut groups = Fp8Group::plan(catalog, config)?;
            for group in &mut groups {
                group.modules = Some(Fp8Modules::load(&group.directory, group.bf16_directory.as_deref(), &cuteafd_loader_plan::plan::fp8_prefill::Policy::from_env().map_err(anyhow::Error::msg)?)?);
            }
            return Ok(Self::Fp8(Some(groups)));
        }
        if catalog.exl3().is_some() {
            let directory = config.exl3_directory(catalog)?;
            let exports = config.exl3_exports(catalog.exl3().context("EXL3 worker needs its catalog")?.codebook())?;
            Exl3Worker::validate_exports(&directory, config.capacity, config.rank, exports)?;
            config.validate_exl3_residency(catalog, &directory)?;
            return Self::warm_exl3(library, &directory, config.capacity, exports,
                Exl3Worker::input_format(config.model_admission.as_ref())?);
        }
        let started = std::time::Instant::now();
        let nvfp4 = catalog.nvfp4().is_some();
        let compiled = config.compiled_capacity()?;
        let mut roles = Vec::new();
        let mut kernels = Vec::new();
        for index in config.resident_layers(catalog.routed_experts().layers)? {
            let layer = config.selection(index)?;
            if roles.contains(&layer.role()) { continue; }
            roles.push(layer.role());
            ensure!(roles.len() <= 2, "native rank has more than two adjacent width roles");
            let info = layer.select_info(library, compiled, nvfp4)?;
            let mut capacities = vec![compiled];
            if crate::shared::experts::execution::compact_output_role(info.role) {
                if compiled > 1 { capacities.push(1); }
                let grouped = crate::shared::experts::execution::grouped_decode_rows(layer, library, compiled, nvfp4)?;
                if compiled > grouped { capacities.push(grouped); }
            }
            for rows in capacities { kernels.push(layer.select_kernel(library, rows, nvfp4)?); }
        }
        tracing::info!(rank = config.rank, width_states = roles.len(), kernel_states = kernels.len(),
            warm_ms = started.elapsed().as_secs_f64() * 1000., "native width modules warmed");
        Ok(Self::Native { _kernels: kernels })
    }

    pub(super) fn ergo_mxfp4(&self) -> Result<&'a cuteafd_ffi::programs::Programs<'a>> {
        match self { Self::ErgoMxfp4(programs) => Ok(*programs),
            _ => anyhow::bail!("Ergo MXFP4 module owner/backend mismatch") }
    }
    pub(super) fn ergo_exl3(&self) -> Result<&'a cuteafd_ffi::programs::Programs<'a>> {
        match self { Self::ErgoExl3(programs) => Ok(*programs),
            _ => anyhow::bail!("Ergo EXL3 module owner/backend mismatch") }
    }
    pub(super) fn pmul1x(&self) -> Result<&'a cuteafd_ffi::programs::Programs<'a>> {
        match self { Self::Pmul1x(programs) => Ok(*programs),
            _ => anyhow::bail!("PMUL1x module owner/backend mismatch") }
    }
    pub(super) fn exlr8(&self) -> Result<&'a cuteafd_ffi::programs::Programs<'a>> {
        match self { Self::Exlr8(programs) => Ok(*programs),
            _ => anyhow::bail!("EXLR8 module owner/backend mismatch") }
    }
    pub(super) fn qwen4moe(&self) -> Result<&'a cuteafd_ffi::programs::Programs<'a>> {
        match self { Self::Qwen4Moe(programs) => Ok(*programs),
            _ => anyhow::bail!("Qwen4 MoE module owner/backend mismatch") }
    }
    /// Workspace admission and execution must select the same program inventory.
    pub(super) fn exl3_banks(&self) -> Option<&Exl3ClassBanks<'a>> {
        match self {
            Self::Exl3(Exl3Programs::Banks(banks)) => Some(banks),
            _ => None,
        }
    }
    pub(super) fn take_fp8(&mut self) -> Result<Vec<Fp8Group>> {
        match self {
            Self::Fp8(modules) => modules.take().context("FP8 modules already consumed"),
            _ => anyhow::bail!("FP8 module owner/backend mismatch"),
        }
    }
    /// The warmed EXL3 modules for the first execution slot; later slots
    /// (`None`) load their own module set from the same exports, so no two
    /// slots share kernel state.
    pub(super) fn take_exl3(&mut self) -> Result<Option<Vec<Exl3Modules<'a>>>> {
        match self {
            Self::Exl3(Exl3Programs::Ladder(modules)) => Ok(modules.take()),
            _ => anyhow::bail!("EXL3 module owner/backend mismatch"),
        }
    }

    /// The deployment's FITQ 2.0 expert packages admitted on this rank, if this is a FITQ 2.0 worker.
    pub(super) fn fitq2_packages(&self) -> Option<&[cuteafd_core::ExpertPackage]> {
        match self {
            Self::Fitq2 { packages, .. } => Some(packages.as_slice()),
            _ => None,
        }
    }

    /// The warmed FITQ 2.0 modules per active package for the first execution slot; later slots
    /// receive `None` and load their own module sets from the same packages.
    pub(super) fn take_fitq2_modules(&mut self) -> Result<Option<Vec<Vec<Exl3Modules<'a>>>>> {
        match self {
            Self::Fitq2 { modules, .. } => Ok(modules.take()),
            _ => anyhow::bail!("FITQ 2.0 module owner/backend mismatch"),
        }
    }

    /// The package an execution slot builds its EXL3 execution from.
    pub(super) fn exl3_directory(&self, config: &NativeExpertServiceConfig,
        plan: &cuteafd_loader_placement::V41Exl3Residency) -> std::path::PathBuf {
        config.exl3_directory_for(&plan.tiers, plan.codebook, &plan.aot_layout())
    }

    /// The single-pass FITQ 2.0 staged layers & rank plan built during module warmup.
    pub(super) fn take_fitq2_plan(&mut self) -> Result<Fitq2PreparedRank> {
        match self {
            Self::Fitq2 { prepared, .. } => prepared
                .take()
                .context("FITQ 2.0 rank staging plan already consumed"),
            _ => anyhow::bail!("FITQ 2.0 module owner/backend mismatch"),
        }
    }
}

#[cfg(test)]
mod tests {
    /// r5 witness: every Spark worker refused "Ergo MXFP4 needs its source-locked
    /// PROGRAMS.json" because the worker only resolved the table for EXL3 partial
    /// replies, compressed replies or EXLR8, and Ergo MXFP4 replies BF16 by default.
    #[test]
    fn ergo_mxfp4_workers_resolve_the_program_table_with_default_replies() -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        cuteafd_loader_placement::plan::testing::write_ergo_mxfp4_snapshot(root.path());
        let catalog = cuteafd_loader::read_expert_catalog(root.path())?;
        assert!(super::super::ergo_mxfp4::is_checkpoint(&catalog)?);
        // The epilogue alone does not ask for programs: it is an EXL3 notion.
        assert_ne!(super::Exl3Epilogue::for_catalog(&catalog), super::Exl3Epilogue::PartialReplies);
        assert!(super::requires_programs(&catalog)?);
        let source = include_str!("local.rs").rsplit_once("pub(super) fn run(").unwrap().1;
        let gate = source.find("super::modules::requires_programs(catalog)?").expect("worker gate uses requires_programs");
        assert!(gate < source.find("super::modules::WarmModules::load(").unwrap());
        Ok(())
    }

    /// Every execution slot builds its own EXL3 execution: the first takes the
    /// warmed modules, later slots load their own (a second take is not an error).
    #[test]
    fn later_execution_slots_load_their_own_exl3_modules() {
        let mut modules = super::WarmModules::Exl3(super::Exl3Programs::Ladder(Some(Vec::new())));
        assert!(modules.exl3_banks().is_none());
        assert!(modules.take_exl3().unwrap().is_some());
        assert!(modules.take_exl3().unwrap().is_none());
        assert!(modules.take_exl3().unwrap().is_none());
    }

    #[test]
    fn fitq2_rank_plan_is_built_once_in_warmup_and_reused_by_mount() {
        let mut modules = super::WarmModules::Fitq2 {
            modules: Some(Vec::new()),
            packages: Vec::new(),
            prepared: None,
        };
        assert!(modules.take_fitq2_modules().unwrap().is_some());
        assert!(modules.take_fitq2_modules().unwrap().is_none());
        assert!(modules.take_fitq2_plan().is_err());

        let backend = include_str!("backend.rs");
        let load_fitq2_body = backend
            .split("pub(super) fn load_fitq2<")
            .nth(1)
            .and_then(|s| s.split("pub(super) fn load_exl3<").next())
            .expect("backend::load_fitq2 body");
        assert!(
            !load_fitq2_body.contains("plan_rank_staging("),
            "backend::load_fitq2 must reuse the prepared rank plan from WarmModules::load_fitq2 \
             instead of rebuilding it"
        );
        assert!(
            !load_fitq2_body.contains("validate_packages_and_tile_order("),
            "backend::load_fitq2 must reuse the validated package from WarmModules::load_fitq2"
        );
        let local = include_str!("local.rs");
        assert!(
            local.contains("modules.take_fitq2_plan()?"),
            "local.rs must pass the prepared FITQ 2.0 plan from module warmup into backend::load_fitq2"
        );
    }

    #[test]
    fn owner_binds_primary_context_without_census_before_all_backends() {
        let worker = include_str!("local.rs");
        let context = worker.split("census.sample(\"before_context\", None)?;").nth(1).unwrap();
        let first_statement = context.lines().map(str::trim)
            .find(|line| !line.is_empty() && !line.starts_with("//")).unwrap();
        assert_eq!(first_statement, "library.cuda_set_device(library.cuda_get_device()?)?;");
        let modules = context.find("super::modules::WarmModules::load(").unwrap();
        let execution = context.find("weights.execution(&library").unwrap();
        // Warm-up and execution stay on the synchronous GPU owner, not a
        // separate census thread with a different thread-local context.
        let owner = &context[..execution];
        assert!(modules < execution);
        for handoff in [".spawn(", "spawn_blocking(", ".await"] {
            assert!(!owner.contains(handoff), "CUDA owner handed off through {handoff}");
        }
    }

    #[test]
    fn ergo_mxfp4_group_plan_uses_ergo_mxfp4_recipe_and_warm_load_fails_closed() -> anyhow::Result<()> {
        use anyhow::Context as _;
        const CHILD: &str = "CUTEAFD_TEST_ERGO_FP8_MODULES";
        if std::env::var_os(CHILD).is_none() {
            let test_name = format!(
                "{}::ergo_mxfp4_group_plan_uses_ergo_mxfp4_recipe_and_warm_load_fails_closed",
                module_path!().split_once("::").expect("crate-qualified module path").1
            );
            let output = std::process::Command::new(std::env::current_exe()?)
                .args(["--exact", &test_name, "--nocapture"])
                .env(CHILD, "1")
                .env_remove("CUTEAFD_SPARK_REPLY_FORMAT")
                .env_remove("CUTEAFD_SPARK_PREFILL_REPLY_FORMAT")
                .env_remove("CUTEAFD_SPARK_DECODE_REPLY_FORMAT")
                .output()?;
            anyhow::ensure!(
                output.status.success(),
                "Ergo FP8 module child failed ({}):\nstdout:\n{}\nstderr:\n{}",
                output.status,
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            return Ok(());
        }

        cuteafd_core::set_expert_geometry(cuteafd_core::ExpertGeometry::ERGO)
            .map_err(|prev| anyhow::anyhow!("Ergo module test requires clean geometry, found {prev:?}"))?;
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let sandbox = tempfile::tempdir_in(fixture.directory())?;
        let snapshot = sandbox.path().join("ergo-mxfp4");
        cuteafd_loader_placement::plan::testing::write_ergo_mxfp4_snapshot(&snapshot);
        let catalog = cuteafd_loader::read_expert_catalog(&snapshot)?;
        assert!(catalog.fp8().is_some());
        assert!(catalog.per_expert_output_norm());

        let lib_dir = fixture.directory().join("lib");
        let tp4_w1024 = lib_dir.join("fp8/fp8-ergo/tp4-w1024");
        std::fs::create_dir_all(&tp4_w1024)?;
        std::fs::hard_link(fixture.module_path(), tp4_w1024.join("libcuteafd_fp8moe.so"))?;

        // ABI7 | format=2 (Mxfp4) | activation=5 (Relu2) | projection=1 (Bf16)
        let mut words = [
            7 | (2 << 8) | (5 << 16) | (1 << 24),
            8192, 1024, 256, 8, 4096, 4, 7, 0, 4, 1, 16, 128, 4096, 0, 0, 0, 0, 1.0f32.to_bits(), 0,
        ];
        fixture.configure_fp8(&library, &words, &[1024, 1024, 4096, 4096, 0, 0, 0, 0])?;

        let mut config = crate::shared::experts::service::NativeExpertServiceConfig {
            attention: Default::default(),
            library: lib_dir.join("libnative.so"),
            exl3_aot_dir: None,
            exl3_schedule: Default::default(),
            fitq_programs: Default::default(),
            fp8_package: None,
            snapshot,
            exlr8_manifest: None,
            exlr8_prefill_activations: Default::default(),
            rank: 0,
            world: 4,
            model_admission: Some(cuteafd_transport::worker_selection::ModelAdmission {
                executions: cuteafd_core::SparkExecutions::admit(&[16], 4096, 4096, 1, &[16, 4096])?,
                endpoints: vec![cuteafd_core::SparkEndpoint {
                    ring_depth: None,
                    capacity: 4096,
                    ingress: cuteafd_core::SparkIngress::Fp8K32,
                    partial_reply_bytes: None,
                }],
                rings: cuteafd_core::SparkRings {
                    max_frame_bytes: 64 << 20,
                    depth: 4,
                    slot_bytes: 8 << 20,
                    alignment: 4096,
                },
            }),
            selected_layers: Some(vec![1]),
            capacity: 4096,
            device_budget: 1 << 40,
            max_frame_bytes: 64 << 20,
            rdma_endpoints: 1,
            declared_world: crate::shared::spark_topology::world(4)?,
            native_spark_roles: crate::shared::experts::service::NativeSparkRoles::Mxfp4,
            bf16_ingress: false,
            ergo_replies: None,
            fitq_slot_class: None,
            encoder: None,
            audio_encoder: None,
            sidecars: None,
        };

        // Exact package selection + metadata contract checks validate `fp8-ergo/tp4-w1024` and ReLU^2,
        // while `Fp8Group::plan` refuses serving admission until `ergo:mxfp4` is exported.
        let layer_tensors = catalog.fp8().context("Ergo MXFP4 tensors")?.for_layer(1)?;
        let default_dir = super::fp8::package_directory(&config.library, 4, layer_tensors.format());
        let (selected_dir, slicing) = super::fp8::exact_layout(&default_dir, &layer_tensors, 4, 0);
        assert_eq!(selected_dir, tp4_w1024);
        assert_eq!(slicing, cuteafd_loader_placement::formats::fp8_experts::Slicing::Blocks(32));
        super::fp8::package_metadata(&tp4_w1024, &layer_tensors, &[1], 4, 0, slicing)?;

        let plan_err = format!("{:#}", super::Fp8Group::plan(&catalog, &config).err().context("unexported ergo:mxfp4 must fail serving plan")?);
        assert!(
            plan_err.contains("missing Spark package recipe") && plan_err.contains("ergo:mxfp4"),
            "expected unexported ergo:mxfp4 serving recipe refusal, got {plan_err}"
        );

        // Incompatible package activation (SiLU instead of ReLU^2) must be rejected by metadata check.
        words[0] = 7 | (2 << 8) | (1 << 16) | (1 << 24);
        fixture.configure_fp8(&library, &words, &[1024, 1024, 4096, 4096, 0, 0, 0, 0])?;
        assert!(super::fp8::package_metadata(&tp4_w1024, &layer_tensors, &[1], 4, 0, slicing).is_err());

        // Native E2 partial replies now exist, but a generic package never
        // substitutes for their actual source-locked native program table.
        words[0] = 7 | (2 << 8) | (5 << 16) | (1 << 24);
        fixture.configure_fp8(&library, &words, &[1024, 1024, 4096, 4096, 0, 0, 0, 0])?;
        let error = super::WarmModules::load(&library, &catalog, &config, None)
            .err()
            .context("Ergo MXFP4 WarmModules::load must fail closed without native program table")?;
        assert!(error.to_string().contains("source-locked PROGRAMS.json"), "{error:#}");
        // The worker resolves the table from the same answer (local::run), so it
        // can never reach this refusal with a packaged PROGRAMS.json.
        assert!(super::requires_programs(&catalog)?);

        // Direct fallback into Fp8Group::plan without `ergo` recipe suffix must fail cleanly.
        config.fp8_package = Some(sandbox.path().join("missing/fp8-ergo/tp4"));
        assert!(super::Fp8Group::plan(&catalog, &config).is_err());
        Ok(())
    }

    /// Stand-ins for Ling-3.3's FP8 packages on `world` Sparks, whose programs record `scratch` for the rows of `CAPACITIES`.
    fn ling33_packages(packages: &std::path::Path, world: u32, widths: &[u32], scratch: impl Fn(u32) -> [u64; 8])
        -> anyhow::Result<Vec<(cuteafd_ffi::native_library_lifetime_fixture::Fixture, cuteafd_ffi::NativeLibrary)>> {
        let mut fixtures = Vec::new();
        for (family, activation, limit) in [("ling33", 6u32, 0.0f32), ("ling33_post10", 2, 10.0)] {
            for &width in widths {
                let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
                let library = fixture.load()?;
                fixture.configure_fp8(&library, &[7 | (1 << 8) | (activation << 16) | (1 << 24), 4096, width, 512, 8, 1280, world, 7, limit.to_bits(), 8,
                    1, 16, 64, 128, 256, 1024, 2752, 4096, 1.0f32.to_bits(), 0], &scratch(width))?;
                fixture.configure_fp8_segments(&library)?;
                let directory = packages.join(format!("fp8-{family}/tp{world}-w{width}"));
                std::fs::create_dir_all(&directory)?;
                std::os::unix::fs::symlink(fixture.module_path(), directory.join("libcuteafd_fp8moe.so"))?;
                fixtures.push((fixture, library));
            }
        }
        Ok(fixtures)
    }

    fn ling33_config(library: std::path::PathBuf, snapshot: std::path::PathBuf, world: usize)
        -> anyhow::Result<crate::shared::experts::service::NativeExpertServiceConfig> {
        Ok(crate::shared::experts::service::NativeExpertServiceConfig {
            attention: Default::default(), library, exl3_aot_dir: None, exl3_schedule: Default::default(),
            fitq_programs: Default::default(), fp8_package: None, snapshot, exlr8_manifest: None, exlr8_prefill_activations: Default::default(),
            rank: 0, world, model_admission: None, selected_layers: None, capacity: 4096, device_budget: 1 << 40,
            max_frame_bytes: 64 << 20, rdma_endpoints: 1, declared_world: crate::shared::spark_topology::world(world)?,
            native_spark_roles: crate::shared::experts::service::NativeSparkRoles::None, bf16_ingress: false, ergo_replies: None,
            fitq_slot_class: None, encoder: None, audio_encoder: None, sidecars: None,
        })
    }

    /// Ling-3.3-flash's own checkpoint (#1393): a rank of four has two widths and two activations, so four packages, picked
    /// by layer. The process's geometry has no family for them. The class banks of Ling-3.2 are not for it.
    #[test]
    fn ling33_official_fp8_layers_pick_their_package_by_activation_and_width() -> anyhow::Result<()> {
        use cuteafd_loader_placement::formats::fp8_experts::Slicing;
        let sandbox = tempfile::tempdir()?;
        let snapshot = sandbox.path().join("snapshot");
        std::fs::create_dir(&snapshot)?;
        cuteafd_loader::plan::testing::write_ling33_official_snapshot(&snapshot);
        let catalog = cuteafd_loader::read_expert_catalog(&snapshot)?;
        assert!(cuteafd_loader_ling3::plan::experts::ling::LingRoutedCatalog::from_catalog(&catalog).is_none());
        assert!(!super::requires_programs(&catalog)?);

        let packages = sandbox.path().join("lib/fp8");
        let _fixtures = ling33_packages(&packages, 4, &[384, 256], |_| [1024, 1024, 4096, 4096, 4096, 8192, 8192, 16384])?;
        let mut config = ling33_config(sandbox.path().join("lib/libnative.so"), snapshot, 4)?;
        config.selected_layers = Some((22..72).collect());
        let recipe = cuteafd_loader_placement::plan::experts_core::spark_serving_recipe("ling33:fp8 + ling33_post10:fp8", 1280, 4)?;
        for rank in 0..4 {
            config.rank = rank;
            let groups = super::Fp8Group::plan_for_family(&catalog, &config, None)?;
            assert_eq!(groups.len(), 4, "rank {rank}");
            let mut held = Vec::new();
            for group in &groups {
                assert_eq!(group.slicing, Slicing::Blocks(128));
                assert_eq!(group.scratch, 16384);
                for &layer in &group.layers {
                    let family = if layer < 64 { "ling33" } else { "ling33_post10" };
                    let width = recipe.widths[recipe.rank_for_layer(rank, layer)];
                    assert_eq!(group.directory, packages.join(format!("fp8-{family}/tp4-w{width}")), "layer {layer} of rank {rank}");
                    held.push(layer);
                }
            }
            held.sort_unstable();
            assert_eq!(held, (22..72).collect::<Vec<_>>());
        }
        // One package by hand cannot serve both activations.
        config.fp8_package = Some(packages.join("fp8-ling33/tp4"));
        let refused = format!("{:#}", super::Fp8Group::plan_for_family(&catalog, &config, None).err().unwrap());
        assert!(refused.contains("fp8-ling33;"), "{refused}");
        // Nor does the clamped layers' package stand in for the other one.
        config.fp8_package = None;
        config.selected_layers = Some(vec![64]);
        // In another place: the loader gives a path it has opened before the library it had then.
        let wrong = sandbox.path().join("wrong/fp8");
        std::fs::create_dir_all(&wrong)?;
        for family in ["ling33", "ling33_post10"] { std::os::unix::fs::symlink(packages.join("fp8-ling33"), wrong.join(format!("fp8-{family}")))?; }
        config.library = sandbox.path().join("wrong/libnative.so");
        let refused = format!("{:#}", super::Fp8Group::plan_for_family(&catalog, &config, None).err().unwrap());
        assert!(refused.contains("expert layer 64") && refused.contains("SiluFp32Once"), "{refused}");
        Ok(())
    }

    /// #1393: what the plan charges a Spark for the vendor's Ling-3.3-flash is what the worker admits, term by term. The
    /// worker loads before it allocates its workspace, so neither side adds the loader's buffers to the workspace.
    #[test]
    fn ling33_plan_charges_a_spark_what_the_worker_admits() -> anyhow::Result<()> {
        use cuteafd_core::memory_layout::{spark_arena_driver_overhead_bytes, spark_worker_future_bytes};
        use cuteafd_loader_ling33::families::ling33::{catalog::Catalog, launch::{Bank, Launch, LaunchRequest}, routed::GEOMETRY, routed_fp8, programs::Purpose};
        use cuteafd_loader_placement::plan::{fitq_decode, fitq_prefill};
        let sandbox = tempfile::tempdir()?;
        let snapshot = sandbox.path().join("snapshot");
        std::fs::create_dir(&snapshot)?;
        cuteafd_loader::plan::testing::write_ling33_official_snapshot(&snapshot);
        let programs = cuteafd_loader::plan::testing::write_ling33_official_programs(&snapshot);
        let experts = cuteafd_loader::read_expert_catalog(&snapshot)?;
        let view = cuteafd_loader_placement::plan::checkpoint::CheckpointView::select(&snapshot, cuteafd_loader_placement::plan::checkpoint::CoreView::Original)?;
        let catalog = std::sync::Arc::new(Catalog::open(&view)?);
        // A pair takes its rows and its slice six times; the plan's bound covers the tables that come on top.
        let scratch = |width: u32| routed_fp8::CAPACITIES.map(|rows| u64::from(rows) * 8 * (2 * 4096 + 6 * u64::from(width)));
        for sparks in [4usize, 6] {
            let launch = Launch::open(&view, catalog.clone(), &LaunchRequest { purpose: Purpose::Plan, programs: &programs, sms: &[188, 188], sparks,
                decode_rows: 64, prefill_rows: 4096, waves: 2, context: 32768, sequences: 8, kv_cache: cuteafd_core::MlaKvLayout::Fp8, kda_state: cuteafd_loader_ling33::families::ling33::cache::KdaState::F32,
                prefill: fitq_prefill::Request::Auto, decode: fitq_decode::Request::AUTO })?;
            let Bank::Fp8(bank) = &launch.bank else { anyhow::bail!("not the FP8 experts") };
            let recipe = bank.recipe.as_ref().unwrap();
            let widths = Vec::from_iter(std::collections::BTreeSet::from_iter(recipe.widths.iter().map(|&width| width as u32)));
            let root = sandbox.path().join(format!("lib{sparks}"));
            let _fixtures = ling33_packages(&root.join("fp8"), sparks as u32, &widths, scratch)?;
            let mut config = ling33_config(root.join("libnative.so"), snapshot.clone(), sparks)?;
            let executions = launch.spark_executions()?;
            config.model_admission = Some(crate::shared::spark_start::model(GEOMETRY, launch.shape.most_rows(), executions.clone())?);
            let (order, charges) = (launch.order(), launch.spark_charges()?);
            // All on the Sparks, what two cards leave, and the clamped layers alone.
            for (held, packages) in [(0, 4), (18, 4), (60, 2)] {
                config.selected_layers = Some({ let mut layers = order[held..].to_vec(); layers.sort_unstable(); layers });
                for rank in 0..sparks {
                    let case = format!("rank {rank} of {sparks}, {held} layers on the cards");
                    config.rank = rank;
                    let mut groups = super::Fp8Group::plan_for_family(&experts, &config, None)?;
                    assert_eq!((groups.len(), bank.spark_packages(rank, &order[held..])?), (packages, packages), "{case}");
                    for group in &mut groups {
                        assert!(group.bf16_directory.is_none());
                        group.modules = Some(super::Fp8Modules::load(&group.directory, None, &Default::default())?);
                    }
                    let admitted = super::super::backend::admit_fp8(&config, GEOMETRY, 0, &groups)?;
                    let (peak, charge) = (&admitted.peak, charges[held][rank]);

                    // Weights and the driver's page tables for them.
                    assert_eq!(charge.experts, admitted.totals.resident as u64, "{case}");
                    assert_eq!(peak.headroom as u64, spark_worker_future_bytes(None, charge.experts).unwrap(), "{case}");
                    assert!(charge.runtime + spark_arena_driver_overhead_bytes(charge.experts) >= peak.headroom as u64, "{case}");
                    // The largest projection's buffers while loading.
                    let load = order[held..].iter().map(|&layer| bank.load(layer, sparks, rank)).collect::<anyhow::Result<Vec<_>>>()?;
                    let largest = |of: fn(&routed_fp8::Fp8Load) -> u64| load.iter().map(of).max().unwrap();
                    let (host, pinned) = (largest(|load| load.host), largest(|load| load.pinned));
                    assert_eq!((host, pinned), (admitted.totals.host as u64, admitted.totals.pinned as u64), "{case}");
                    // Requests, routes, outputs and pinned tables of every package; one scratch for each execution.
                    let planned = bank.spark_workspace(&executions, packages)?;
                    let scratch = |workspace: cuteafd_core::expert_geometry::SparkWorkspaceBytes| (workspace.pinned_bytes, workspace.device_bytes);
                    let ((plan_pinned, plan_device), (pinned_tables, device)) = (scratch(planned), scratch(admitted.workspace));
                    assert_eq!(plan_pinned, pinned_tables, "{case}");
                    assert!(plan_device >= device && plan_device - device < 512 << 20, "{case}: {plan_device} for {device}");
                    // The exchange, the row indices, the reply prefixes and the rings.
                    let io = (peak.exchange + peak.row_indices + peak.endpoint_staging + peak.rings) as u64;
                    assert_eq!(charge.owners, planned.total().unwrap() + io, "{case}");

                    // Both peaks lie under the plan's, and the push path's as well: its ring is smaller than the mount's pinned buffer.
                    let page_tables = spark_arena_driver_overhead_bytes(charge.experts);
                    assert_eq!(charge.load, host + pinned, "{case}");
                    let most = charge.experts + charge.runtime + page_tables + charge.owners.max(charge.load);
                    assert!(peak.load_peak.max(peak.serve_peak) as u64 <= most, "{case}");
                    assert!((cuteafd_ffi::push_ring::DEFAULT_SLOTS * cuteafd_ffi::push_ring::DEFAULT_SLOT_BYTES) as u64 <= pinned, "{case}");
                    // A budget for serving and not for the mount's reader: only a push that SparkNest requires starts in it.
                    if (sparks, held, rank) == (4, 18, 0) {
                        assert!(peak.load_peak > peak.serve_peak, "{case}");
                        config.device_budget = peak.serve_peak;
                        for push in [false, true] {
                            let error = admitted.check_budget(&config, push).unwrap_err().to_string();
                            assert!(error.contains("exceed budget"), "{error}");
                        }
                        super::super::tests::sparknest_namespace(&snapshot)?;
                        assert!(admitted.check_budget(&config, false).is_err());
                        admitted.check_budget(&config, true)?;
                        config.device_budget -= 1;
                        assert!(admitted.check_budget(&config, true).is_err());
                    }
                    eprintln!("{case}: experts {} owners {} (workspace {} + {io}) host {host} pinned {pinned} load {}; worker load {} serve {}",
                        charge.experts, charge.owners, planned.total().unwrap(), charge.load, peak.load_peak, peak.serve_peak);
                }
            }
        }
        Ok(())
    }

    /// #768 R1 #5 regression: Ling FP8 Spark `Once0` (`SiluFp32Once`) and `Post10` banks must carry
    /// the explicit `m64` brick capacity into scratch sizing and worker dispatch (`launch_capacity`),
    /// so short waves (`rows < 64`, e.g. 1 or 8) succeed on `Once0` with `m64`-sized scratch instead
    /// of failing in `Fp8MoeModule::launch`'s implicit nearest-capacity selector.
    #[test]
    fn ling_fp8_spark_once0_short_wave_dispatches_explicit_m64_brick_and_scratch() -> anyhow::Result<()> {
        use crate::shared::{
            experts::{
                execution::HostExpertExchange,
                fp8::{worker::Fp8Worker, Fp8Experts, Fp8Layer, Fp8Modules, Fp8Weights},
                ling_banks::Fp8Bank,
            },
            memory::{DeviceAllocation, HostAllocation},
        };
        use anyhow::Context as _;
        use cuteafd_core::expert_geometry::LingFixed64;
        use cuteafd_ffi::{native_library_lifetime_fixture::Fixture, CuteafdDeviceBuffer};
        use cuteafd_loader_ling3::families::ling3::{Ling3Attention, Ling3Config};
        use cuteafd_loader_plan::plan::testing::{fp8, t, write_snapshot};
        use cuteafd_transport::{
            expert::{BackboneRequest, EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16},
            ExpertProtocolV2Request, ExpertProtocolV2RequestView, ExpertProtocolV2RouteEntry,
            ExpertProtocolV2RowDescriptor, ExpertV2Dtype, ExpertV2SourceKind,
            ProtocolV2RequestDevicePayload, EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN,
        };
        use std::rc::Rc;

        const CHILD: &str = "CUTEAFD_TEST_LING_FP8_SPARK_ONCE0";
        if std::env::var_os(CHILD).is_none() {
            let test_name = format!(
                "{}::ling_fp8_spark_once0_short_wave_dispatches_explicit_m64_brick_and_scratch",
                module_path!().split_once("::").expect("crate-qualified module path").1
            );
            let output = std::process::Command::new(std::env::current_exe()?)
                .args(["--exact", &test_name, "--nocapture"])
                .env(CHILD, "1")
                .env_remove("CUTEAFD_SPARK_REPLY_FORMAT")
                .env_remove("CUTEAFD_SPARK_PREFILL_REPLY_FORMAT")
                .env_remove("CUTEAFD_SPARK_DECODE_REPLY_FORMAT")
                .output()?;
            anyhow::ensure!(
                output.status.success(),
                "Ling FP8 Once0 child failed ({}):\nstdout:\n{}\nstderr:\n{}",
                output.status,
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            return Ok(());
        }

        let geometry = cuteafd_core::ExpertGeometry::ling3("once0-v1").map_err(anyhow::Error::msg)?;
        cuteafd_core::set_expert_geometry(geometry)
            .map_err(|prev| anyhow::anyhow!("Ling FP8 Spark test requires clean geometry, found {prev:?}"))?;

        // Build a 4-layer official-geometry Ling FP8 snapshot: layers 1 & 2 Once0, layer 3 Post10.
        let mut cfg_json: serde_json::Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../cuteafd-loader/src/families/ling3/fixtures/config.json"
        )))?;
        cfg_json.as_object_mut().unwrap().remove("vision_config");
        cfg_json.as_object_mut().unwrap().remove("quantization_config");
        let text = &mut cfg_json["text_config"];
        for (k, v) in [
            ("num_hidden_layers", serde_json::json!(4)),
            ("first_k_dense_replace", serde_json::json!(1)),
            ("layer_group_size", serde_json::json!(4)),
            ("expert_swiglu_limit_list", serde_json::json!([0, 0, 0, 10.0])),
            ("share_expert_swiglu_limit_list", serde_json::json!([0, 0, 0, 10.0])),
        ] {
            text[k] = v;
        }
        let cfg = Ling3Config::from_hf(&cfg_json)?;
        let (h, heads, v) = (cfg.hidden, cfg.heads, cfg.vocab);
        let mut tensors = vec![
            t("model.word_embeddings.weight", "BF16", &[v, h]),
            t("lm_head.weight", "BF16", &[v, h]),
            t("model.norm.weight", "BF16", &[h]),
        ];
        for layer in 0..cfg.layers {
            let b = format!("model.layers.{layer}");
            for norm in ["input_layernorm", "post_attention_layernorm"] {
                tensors.push(t(format!("{b}.{norm}.weight"), "BF16", &[h]));
            }
            let a = format!("{b}.attention");
            if cfg.attention[layer] == Ling3Attention::Kda {
                let d = cfg.kda_width();
                for proj in ["q_proj", "k_proj", "v_proj", "f_proj", "g_proj"] {
                    tensors.extend(fp8(&format!("{a}.{proj}"), d, h, None));
                }
                tensors.push(t(format!("{a}.b_proj.weight"), "BF16", &[heads, h]));
                tensors.extend(fp8(&format!("{a}.o_proj"), h, d, None));
                for conv in ["q_conv1d", "k_conv1d", "v_conv1d"] {
                    tensors.push(t(format!("{a}.{conv}.weight"), "BF16", &[d, 1, cfg.conv_kernel]));
                }
                tensors.push(t(format!("{a}.A_log"), "F32", &[heads]));
                tensors.push(t(format!("{a}.dt_bias"), "F32", &[d]));
                tensors.push(t(format!("{a}.o_norm.weight"), "BF16", &[cfg.kda_head_dim]));
            } else {
                tensors.extend(fp8(&format!("{a}.q_a_proj"), cfg.q_lora_rank, h, None));
                tensors.extend(fp8(&format!("{a}.q_b_proj"), heads * cfg.q_head_dim(), cfg.q_lora_rank, None));
                tensors.extend(fp8(&format!("{a}.kv_a_proj_with_mqa"), cfg.kv_lora_rank + cfg.qk_rope_dim, h, None));
                tensors.extend(fp8(&format!("{a}.kv_b_proj"), heads * (cfg.qk_nope_dim + cfg.v_head_dim), cfg.kv_lora_rank, None));
                tensors.extend(fp8(&format!("{a}.dense"), h, heads * cfg.v_head_dim, None));
                tensors.push(t(format!("{a}.g_proj.weight"), "BF16", &[heads, h]));
                tensors.push(t(format!("{a}.q_a_layernorm.weight"), "BF16", &[cfg.q_lora_rank]));
                tensors.push(t(format!("{a}.kv_a_layernorm.weight"), "BF16", &[cfg.kv_lora_rank]));
            }
            let m = format!("{b}.mlp");
            let push_ffn = |out: &mut Vec<_>, p: String, i: usize| {
                out.extend(fp8(&format!("{p}.gate_proj"), i, h, None));
                out.extend(fp8(&format!("{p}.up_proj"), i, h, None));
                out.extend(fp8(&format!("{p}.down_proj"), h, i, None));
            };
            if !cfg.is_moe(layer) {
                push_ffn(&mut tensors, m, cfg.dense_intermediate);
                continue;
            }
            tensors.push(t(format!("{m}.gate.weight"), "BF16", &[cfg.experts, h]));
            tensors.push(t(format!("{m}.gate.expert_bias"), "F32", &[cfg.experts]));
            push_ffn(&mut tensors, format!("{m}.shared_experts"), cfg.shared_intermediate);
            for expert in 0..cfg.experts {
                push_ffn(&mut tensors, format!("{m}.experts.{expert}"), cfg.moe_intermediate);
            }
        }

        const BRICK: usize = LingFixed64::FP8_CAPACITY;
        const ONCE0_SCRATCH_M16: u64 = 1024;
        const ONCE0_SCRATCH_M64: u64 = 16384;
        const POST10_SCRATCH_M16: u64 = 1024;
        const POST10_SCRATCH_M64: u64 = 24576;

        let once0_fixture = Fixture::build_for_tests()?;
        // #1029: a Ling BF16-only WIP role ships the expert banks without
        // the standalone compressed-reply kernels. Resolve with that layout.
        std::fs::remove_file(once0_fixture.directory().join("libcuteafd_kernels.so"))?;
        let once0_lib = once0_fixture.load()?;
        once0_fixture.quiet_events(&once0_lib, true)?;
        once0_lib.cuda_set_device(0)?;
        once0_fixture.configure_memory(&once0_lib, 0, 1 << 30)?;
        once0_fixture.queued_experts(&once0_lib)?;

        let post10_fixture = Fixture::build_for_tests()?;
        let post10_lib = post10_fixture.load()?;
        post10_fixture.quiet_events(&post10_lib, true)?;
        post10_lib.cuda_set_device(0)?;
        post10_fixture.configure_memory(&post10_lib, 0, 1 << 30)?;
        post10_fixture.queued_experts(&post10_lib)?;

        let sandbox = tempfile::tempdir_in(once0_fixture.directory())?;
        let snapshot = sandbox.path().join("ling3-fp8");
        write_snapshot(&snapshot, &cfg_json, &tensors, None);
        let catalog = cuteafd_loader::read_expert_catalog(&snapshot)?;
        let banks = cuteafd_loader_ling3::plan::experts::ling::LingRoutedCatalog::from_catalog(&catalog)
            .context("Ling FP8 Spark banks")?.spark_banks(2, &[1, 2, 3])?;
        assert!(!super::requires_programs(&catalog)?);
        let rank0_banks = &banks[0];

        // Directory names match `LingBankKey::directory()` (`tp2-w640-*`) so slicing resolves `Blocks(128)`.
        let once0_dir = sandbox.path().join("fp8-ling3/spark/tp2-w640-once0");
        let post10_dir = sandbox.path().join("fp8-ling3/spark/tp2-w640-post10");
        std::fs::create_dir_all(&once0_dir)?;
        std::fs::create_dir_all(&post10_dir)?;
        std::fs::hard_link(once0_fixture.module_path(), once0_dir.join("libcuteafd_fp8moe.so"))?;
        std::fs::hard_link(post10_fixture.module_path(), post10_dir.join("libcuteafd_fp8moe.so"))?;

        // ABI7 | format=1 (Fp8) | activation=6 (SiluFp32Once, limit 0) / activation=2 (SiluPostClampFp32Product, limit 10)
        // | projection=1 (Bf16) | wire_input=7 (FP8-K32) | capacities=[1, 16, 64]
        let once0_words = [
            7 | (1 << 8) | (6 << 16) | (1 << 24),
            geometry.hidden, 640, geometry.experts, geometry.topk, geometry.intermediate,
            2, 7, 0, 3, 1, 16, BRICK as u32, 0, 0, 0, 0, 0, 1.0f32.to_bits(), 0,
        ];
        let post10_words = [
            7 | (1 << 8) | (2 << 16) | (1 << 24),
            geometry.hidden, 640, geometry.experts, geometry.topk, geometry.intermediate,
            2, 7, 10.0f32.to_bits(), 3, 1, 16, BRICK as u32, 0, 0, 0, 0, 0, 1.0f32.to_bits(), 0,
        ];
        once0_fixture.configure_fp8(&once0_lib, &once0_words, &[ONCE0_SCRATCH_M16, ONCE0_SCRATCH_M16, ONCE0_SCRATCH_M64, 0, 0, 0, 0, 0])?;
        post10_fixture.configure_fp8(&post10_lib, &post10_words, &[POST10_SCRATCH_M16, POST10_SCRATCH_M16, POST10_SCRATCH_M64, 0, 0, 0, 0, 0])?;

        // Plan with a small worker capacity (16 < 64): scratch MUST still be sized for the explicit m64 brick!
        let mut config = crate::shared::experts::service::NativeExpertServiceConfig {
            attention: Default::default(),
            library: once0_fixture.module_path().to_path_buf(),
            exl3_aot_dir: None,
            exl3_schedule: Default::default(),
            fitq_programs: Default::default(),
            fp8_package: None,
            snapshot,
            exlr8_manifest: None,
            exlr8_prefill_activations: Default::default(),
            rank: 0,
            world: 2,
            model_admission: None,
            selected_layers: Some(vec![1, 2, 3]),
            capacity: 16,
            device_budget: 1 << 40,
            max_frame_bytes: 64 << 20,
            rdma_endpoints: 1,
            declared_world: crate::shared::spark_topology::world(2)?,
            native_spark_roles: crate::shared::experts::service::NativeSparkRoles::None,
            bf16_ingress: false,
            ergo_replies: None,
            fitq_slot_class: None,
            encoder: None,
            audio_encoder: None,
            sidecars: None,
        };

        // SAFETY: CPU fixture DSOs implement the static FP8 package ABI.
        let packages = vec![unsafe { Fp8Bank::directory(&once0_dir)? }, unsafe { Fp8Bank::directory(&post10_dir)? }];
        let mut groups = super::Fp8Group::build_ling_spark_groups(
            &catalog, &config, rank0_banks, vec![once0_dir.clone(), post10_dir.clone()], packages,
        )?;
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0].layers, vec![1, 2]);
        assert_eq!(groups[1].layers, vec![3]);
        assert_eq!(groups[0].scratch, ONCE0_SCRATCH_M64 as usize, "Once0 group scratch must use m64 brick, not m16");
        assert_eq!(groups[1].scratch, POST10_SCRATCH_M64 as usize, "Post10 group scratch must use m64 brick, not m16");
        assert_eq!(groups[0].modules.as_ref().unwrap().explicit_capacity(), Some(BRICK));
        assert_eq!(groups[1].modules.as_ref().unwrap().explicit_capacity(), Some(BRICK));
        assert_eq!(groups[0].modules.as_ref().unwrap().workspace_bytes(16)?.0, ONCE0_SCRATCH_M64 as usize);
        assert_eq!(groups[1].modules.as_ref().unwrap().workspace_bytes(16)?.0, POST10_SCRATCH_M64 as usize);

        let build_layer = |layer: usize| Fp8Layer::empty_for_test(layer, 640);
        let dispatch_and_check = |fixture: &Fixture, lib: &cuteafd_ffi::NativeLibrary, worker: &mut Fp8Worker<'_>,
                                  layer: usize, rows: u32, salt: u8| -> anyhow::Result<()> {
            let hidden = geometry.hidden as usize;
            let topk = geometry.topk as usize;
            let prefix = EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN;
            let ids: Vec<u32> = (0..rows as usize * topk).map(|i| ((i * 11 + salt as usize) % geometry.experts as usize) as u32).collect();
            let mut owned = ExpertProtocolV2Request::new(
                100 + rows as u64 + u64::from(salt), 1, layer as u32, geometry.hidden,
                ExpertV2Dtype::Fp8E4m3Ue8m0K32,
                (0..rows).map(|row| ExpertProtocolV2RowDescriptor {
                    row_id: row as u64, source_kind: ExpertV2SourceKind::Decode, source_request_id: 1,
                    token_position: row as u64, route_offset: row * geometry.topk, route_count: geometry.topk,
                }).collect(),
                ids.iter().enumerate().map(|(route, &expert_id)| ExpertProtocolV2RouteEntry {
                    row_index: (route / topk) as u32, expert_id, gate_weight: 2.0,
                }).collect(),
                vec![salt; rows as usize * (hidden + hidden / 32)],
            )?;
            owned.header.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
            let encoded = owned.encode()?;
            let mut frame = HostAllocation::new(lib, encoded.len(), crate::shared::memory::TEST)?;
            frame.bytes_mut().copy_from_slice(&encoded);
            let mut reply = HostAllocation::new(lib, prefix + rows as usize * hidden * 2, crate::shared::memory::TEST)?;
            reply.bytes_mut().fill(0xa5);
            let request = BackboneRequest::parse(frame.bytes(), BRICK as u32)?;
            let view = ExpertProtocolV2RequestView::parse(frame.bytes())?;
            let alias = lib.cuda_host_buffer_device_alias(frame.buffer)?;
            let mapped = ProtocolV2RequestDevicePayload {
                hidden_payload: CuteafdDeviceBuffer {
                    ptr: view.hidden_payload().as_ptr().cast_mut().cast(),
                    bytes: view.hidden_payload().len(), ..alias
                },
                execution_lane: 0,
                response_slot: Some(lib.cuda_host_buffer_device_alias(reply.buffer)?),
            };
            let mut exchange = HostExpertExchange::new(BRICK as u32)?;
            // SAFETY: frame and reply allocations outlive the synchronous execution inside execute_mapped_payload.
            let resp = unsafe { worker.execute_mapped_payload(&request, worker.executor_id(), &mut exchange, mapped)? };
            anyhow::ensure!(resp.is_some(), "expected mapped response for layer {layer} rows {rows}");
            assert_eq!(fixture.last_fp8_launch(lib)?, (BRICK as u32, rows as i32),
                "layer {layer} rows={rows} must dispatch explicit m{BRICK} brick");
            let expected: Vec<u8> = (0..rows as usize).flat_map(|row| {
                let value = u16::from(salt) + ids[row * topk..(row + 1) * topk].iter()
                    .map(|&id| ((id as usize + 1) * 2) as u16).sum::<u16>();
                std::iter::repeat_n(value.to_le_bytes(), hidden).flatten()
            }).collect();
            assert_eq!(&reply.bytes()[prefix..prefix + expected.len()], expected.as_slice(),
                "layer {layer} rows={rows} reply bytes mismatch");
            Ok(())
        };

        // 1. Prepare Once0 weights through the production path (capacity=16 < 64) and verify scratch sizing + dispatch.
        let mut once0_group = groups.remove(0);
        let mut once0_weights = Fp8Weights::prepare_with_modules(
            &once0_lib, &once0_group.tensors, &once0_group.directory, None,
            &once0_group.layers, 2, 0, 16, usize::MAX, once0_group.modules.take(),
        )?;
        assert_eq!(once0_weights.explicit_capacity(), Some(BRICK));
        assert_eq!(once0_weights.slot_scratch_bytes(16)?, ONCE0_SCRATCH_M64 as usize);
        once0_weights.layers = vec![build_layer(1), build_layer(2)];
        let once0_weights = Rc::new(once0_weights);
        // Undersized m16 scratch must be rejected before dispatch.
        let small_scratch = Rc::new(DeviceAllocation::new(&once0_lib, ONCE0_SCRATCH_M16 as usize, crate::shared::memory::TEST)?);
        assert!(Fp8Experts::from_scratch(once0_weights.clone(), 16, small_scratch).is_err());

        let extent16 = cuteafd_core::OwnerExtent {
            owner: cuteafd_core::ExecutionOwner::Decode(0), capacity: 16, compiled: BRICK as u32, staging_rows: 16, buffered_units: 1,
        };
        let once0_scratch = Rc::new(DeviceAllocation::new(&once0_lib, once0_weights.owner_scratch_bytes(extent16)?, crate::shared::memory::TEST)?);
        assert_eq!(once0_scratch.buffer.bytes, ONCE0_SCRATCH_M64 as usize);
        let mut once0_worker = Fp8Worker::with_extent(&once0_lib, once0_weights, 16, Some(once0_scratch), Some(extent16))?;
        once0_worker.bind_layer(0)?;
        for (rows, salt) in [(1u32, 9u8), (8, 13), (16, 17)] {
            dispatch_and_check(&once0_fixture, &once0_lib, &mut once0_worker, 1, rows, salt)?;
        }
        drop(once0_worker);

        // 2. Also exercise Post10 on short waves (< 64) and confirm it dispatches the explicit m64 brick too.
        let mut post10_group = groups.remove(0);
        let mut post10_weights = Fp8Weights::prepare_with_modules(
            &post10_lib, &post10_group.tensors, &post10_group.directory, None,
            &post10_group.layers, 2, 0, 16, usize::MAX, post10_group.modules.take(),
        )?;
        assert_eq!(post10_weights.slot_scratch_bytes(16)?, POST10_SCRATCH_M64 as usize);
        post10_weights.layers = vec![build_layer(3)];
        let post10_weights = Rc::new(post10_weights);
        let post10_scratch = Rc::new(DeviceAllocation::new(&post10_lib, post10_weights.owner_scratch_bytes(extent16)?, crate::shared::memory::TEST)?);
        assert_eq!(post10_scratch.buffer.bytes, POST10_SCRATCH_M64 as usize);
        let mut post10_worker = Fp8Worker::with_extent(&post10_lib, post10_weights, 16, Some(post10_scratch), Some(extent16))?;
        post10_worker.bind_layer(0)?;
        for (rows, salt) in [(1u32, 21u8), (8, 25)] {
            dispatch_and_check(&post10_fixture, &post10_lib, &mut post10_worker, 3, rows, salt)?;
        }
        drop(post10_worker);

        // 3. Full m64 capacity worker dispatching both short (rows=1, 8) and full (rows=64) Once0 waves.
        config.capacity = BRICK as u32;
        // SAFETY: CPU fixture DSOs implement the static FP8 package ABI.
        let packages64 = vec![unsafe { Fp8Bank::directory(&once0_dir)? }, unsafe { Fp8Bank::directory(&post10_dir)? }];
        let mut groups64 = super::Fp8Group::build_ling_spark_groups(
            &catalog, &config, rank0_banks, vec![once0_dir.clone(), post10_dir], packages64,
        )?;
        let mut g0 = groups64.remove(0);
        let mut w64 = Fp8Weights::prepare_with_modules(
            &once0_lib, &g0.tensors, &g0.directory, None, &g0.layers, 2, 0, BRICK, usize::MAX, g0.modules.take(),
        )?;
        w64.layers = vec![build_layer(1), build_layer(2)];
        let w64 = Rc::new(w64);
        let extent64 = cuteafd_core::OwnerExtent {
            owner: cuteafd_core::ExecutionOwner::Prefill, capacity: BRICK as u32, compiled: BRICK as u32, staging_rows: BRICK as u32, buffered_units: 1,
        };
        let s64 = Rc::new(DeviceAllocation::new(&once0_lib, w64.owner_scratch_bytes(extent64)?, crate::shared::memory::TEST)?);
        let mut worker64 = Fp8Worker::with_extent(&once0_lib, w64, BRICK as u32, Some(s64), Some(extent64))?;
        worker64.bind_layer(0)?;
        for (rows, salt) in [(1u32, 31u8), (8, 37), (64, 41)] {
            dispatch_and_check(&once0_fixture, &once0_lib, &mut worker64, 1, rows, salt)?;
        }
        drop(worker64);

        // 4. Negative control: the same Once0 module WITHOUT explicit_capacity fails in implicit dispatch.
        // SAFETY: CPU fixture DSO configured above.
        let implicit_mod = unsafe { Fp8Bank::directory(&once0_dir)?.module()? };
        let mut implicit_weights = Fp8Weights::prepare_with_modules(
            &once0_lib, &g0.tensors, &once0_dir, None, &[1], 2, 0, BRICK, usize::MAX,
            Some(Fp8Modules::from_sealed(&once0_dir, implicit_mod, None)),
        )?;
        implicit_weights.layers = vec![build_layer(1)];
        let mut implicit_worker = Fp8Worker::new(&once0_lib, Rc::new(implicit_weights), BRICK as u32)?;
        implicit_worker.bind_layer(0)?;
        let err = dispatch_and_check(&once0_fixture, &once0_lib, &mut implicit_worker, 1, 8, 55)
            .err().context("implicit Once0 dispatch must fail closed")?;
        assert!(err.to_string().contains("FP32-once FP8 requires an explicit qualified capacity"), "{err:#}");
        Ok(())
    }

}
