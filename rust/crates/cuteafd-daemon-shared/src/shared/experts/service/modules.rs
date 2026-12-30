//! Initialize only installed code; keep owners alive through execution teardown.
use super::*;
use crate::shared::experts::{
    exl3::{execution::{Exl3Epilogue, Exl3InputFormat, Exl3Modules}, worker::Exl3Worker},
    fp8::{self, Fp8Modules},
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
    Exl3(Option<Vec<Exl3Modules<'a>>>),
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
    /// Qwen4 MoE warms nothing: its rank programs bind from the linked role table.
    Qwen4Moe(&'a cuteafd_ffi::programs::Programs<'a>),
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
    Ok((ergo && catalog.exl3().is_some())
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
            Exl3Worker::validate_exports_for(&entry.package, config.capacity, config.rank, exports, entry.ragged)?;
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
                    let cap_dir = exports.directory_for(&entry.package, cap, entry.ragged);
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
        Ok(Self::Exl3(Some(modules)))
    }

    pub(super) fn load(library: &'a NativeLibrary, catalog: &OfficialV41Catalog,
        config: &NativeExpertServiceConfig,
        programs: Option<&'a cuteafd_ffi::programs::Programs<'a>>) -> Result<Self> {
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
                return Ok(Self::Exl3(Some(modules)));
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
        let partial_replies = Exl3Epilogue::for_catalog(catalog) == Exl3Epilogue::PartialReplies;
        if partial_replies {
            let programs = programs.context("partial Spark replies require a program table")?;
            crate::shared::experts::reply::validate_exports(programs, "partial")?;
        } else if cuteafd_core::spark_reply::requested().can_compress() {
            if let Some(tensors) = catalog.fp8() {
                fp8::validate_reply_formats(tensors.format(), cuteafd_core::spark_reply::requested())?;
            }
            let programs = programs.context("compressed Spark reply admission requires a program table")?;
            let kind = if catalog.fp8().is_some() { "fp8" }
            else if catalog.exl3().is_some() { "exl3" } else { "native" };
            crate::shared::experts::reply::validate_exports(programs, kind)?;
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
    pub(super) fn qwen4moe(&self) -> Result<&'a cuteafd_ffi::programs::Programs<'a>> {
        match self { Self::Qwen4Moe(programs) => Ok(*programs),
            _ => anyhow::bail!("Qwen4 MoE module owner/backend mismatch") }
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
            Self::Exl3(modules) => Ok(modules.take()),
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
    /// replies or compressed replies, and Ergo MXFP4 replies BF16 by default.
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
        let mut modules = super::WarmModules::Exl3(Some(Vec::new()));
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

    /// A Spark checks its package against the coordinator's programs while it warms its modules: before it plans
    /// the rank, loads a program or starts the weight loader.
    #[test]
    fn fitq2_packages_are_checked_before_programs_and_weights_load() {
        let at = |text: &str, part: &str| text.find(part).unwrap_or_else(|| panic!("no {part}"));
        let modules = include_str!("modules.rs");
        let warm = modules.split("pub(super) fn load_fitq2(").nth(1)
            .and_then(|s| s.split("pub(super) fn warm_exl3(").next()).expect("WarmModules::load_fitq2 body");
        let checked = at(warm, "validate_packages_and_tile_order(");
        assert!(checked < at(warm, "plan_rank_staging(") && checked < at(warm, "Exl3Modules::load("));
        let local = include_str!("local.rs");
        let warmed = at(local, "WarmModules::load_fitq2(");
        assert!(warmed < at(local, "\"after_expert_modules_before_weights\"") && warmed < at(local, "backend::load_fitq2("));
    }

    #[test]
    fn owner_binds_primary_context_without_census_before_all_backends() {
        let worker = include_str!("local.rs");
        let context = worker.split("census.sample(\"before_context\", None)?;").nth(1).unwrap();
        let first_statement = context.lines().map(str::trim)
            .find(|line| !line.is_empty() && !line.starts_with("//")).unwrap();
        assert_eq!(first_statement, "library.cuda_bind_first_context(library.cuda_get_device()?)?;");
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

    /// The sidecar-only and encoder-only workers create their first context in `run` itself.
    #[test]
    fn every_other_worker_mode_retries_its_first_context() {
        let run = include_str!("../service.rs").split("pub async fn run(").nth(1)
            .and_then(|text| text.split("pub struct NativeExpertServiceConfig").next()).expect("worker entry");
        assert!(!run.contains(".cuda_set_device("));
        let starts: Vec<_> = run.split("start_encoders(").collect();
        assert_eq!(starts.len(), 3, "sidecar-only and encoder-only each start the encoders once");
        for before in &starts[..2] {
            assert_eq!(before.matches(".cuda_bind_first_context(").count(), 1);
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
            fitq_programs: Default::default(), fp8_package: None, snapshot,
            rank: 0, world, model_admission: None, selected_layers: None, capacity: 4096, device_budget: 1 << 40,
            max_frame_bytes: 64 << 20, rdma_endpoints: 1, declared_world: crate::shared::spark_topology::world(world)?,
            native_spark_roles: crate::shared::experts::service::NativeSparkRoles::None, bf16_ingress: false, ergo_replies: None,
            fitq_slot_class: None, encoder: None, audio_encoder: None, sidecars: None,
        })
    }

    /// Ling-3.3-flash's own checkpoint (#1393): a rank of four has two widths and two activations, so four packages, picked
    /// by layer. The process's geometry has no family for them.
    #[test]
    fn ling33_official_fp8_layers_pick_their_package_by_activation_and_width() -> anyhow::Result<()> {
        use cuteafd_loader_placement::formats::fp8_experts::Slicing;
        let sandbox = tempfile::tempdir()?;
        let snapshot = sandbox.path().join("snapshot");
        std::fs::create_dir(&snapshot)?;
        cuteafd_loader::plan::testing::write_ling33_official_snapshot(&snapshot);
        let catalog = cuteafd_loader::read_expert_catalog(&snapshot)?;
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
            let launch = Launch::open(&view, catalog.clone(), &LaunchRequest { purpose: Purpose::Plan, programs: &programs, sms: &[188, 188], sparks, drafts: false,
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

}
