//! Initialize only installed code; keep owners alive through execution teardown.
use cuteafd_loader::plan::checkpoint::Exlr8Codec;
use super::*;
use crate::shared::experts::{
    exl3::{execution::{Exl3Epilogue, Exl3InputFormat, Exl3Modules}, worker::Exl3Worker},
    fp8::{self, Fp8Modules},
    ling_banks::{self, Fp8Bank, LingBankStore},
};
use cuteafd_loader::{families::ling3::routed::LingRoutedRole, plan::experts::LingRankBanks};

pub(super) enum WarmModules<'a> {
    Native { _kernels: Vec<cuteafd_ffi::V41ExpertKernel<'a>> },
    Exl3(Option<Vec<Exl3Modules<'a>>>),
    LingExl3(LingModules<'a>),
    ErgoExl3(&'a cuteafd_ffi::programs::Programs<'a>),
    ErgoMxfp4(&'a cuteafd_ffi::programs::Programs<'a>),
    Fp8(Option<Vec<Fp8Group>>),
    Pmul1x(&'a cuteafd_ffi::programs::Programs<'a>),
    Exlr8(&'a cuteafd_ffi::programs::Programs<'a>),
    /// Qwen4 MoE warms nothing: its rank programs bind from the linked role table.
    Qwen4Moe(&'a cuteafd_ffi::programs::Programs<'a>),
}
/// One Ling rank's authenticated class banks and their warmed modules, in
/// `banks.required()` order; the first execution slot takes the modules.
pub(super) struct LingModules<'a> {
    pub store: LingBankStore,
    pub banks: LingRankBanks,
    pub modules: Option<Vec<Exl3Modules<'a>>>,
}

impl<'a> LingModules<'a> {
    fn load(library: &'a NativeLibrary, config: &NativeExpertServiceConfig, banks: LingRankBanks) -> Result<Self> {
        ensure!(config.exl3_aot_dir.is_none(), "Ling experts load from the role kit beside PROGRAMS.json, not --exl3-aot-dir");
        ensure!(!cuteafd_core::spark_reply::requested().can_compress(), "Ling Spark class banks reply BF16 sums only");
        let format = Exl3Worker::input_format(config.model_admission.as_ref())?;
        ensure!(format == Exl3InputFormat::Bf16, "Ling Spark class banks read BF16 rows only");
        let manifest = config.library.parent().context("native library directory")?.join("../share/PROGRAMS.json");
        let store = LingBankStore::open(&manifest, LingRoutedRole::Spark, &banks)?;
        let modules = banks.required().iter().map(|&key| {
            // SAFETY: the store authenticated this bank; no arenas or weights are allocated.
            unsafe { Exl3Modules::load_sealed(library, store.exl3(key)?, format) }
        }).collect::<Result<Vec<_>>>()?;
        tracing::info!(rank = config.rank, banks = ?banks.required(), "Ling Spark class banks warmed");
        Ok(Self { store, banks, modules: Some(modules) })
    }
}

/// Code and immutable preflight for one homogeneous native group. The module
/// phase validates every package before warming any of them or loading weights.
pub(super) struct Fp8Group {
    pub tensors: cuteafd_loader::formats::fp8_experts::Fp8ExpertTensors,
    pub layers: Vec<usize>,
    pub directory: std::path::PathBuf,
    pub bf16_directory: Option<std::path::PathBuf>,
    pub slicing: cuteafd_loader::formats::fp8_experts::Slicing,
    pub scratch: usize,
    pub io: usize,
    pub modules: Option<Fp8Modules>,
}

impl Fp8Group {
    /// Authenticated Ling FP8 Spark class banks: one `Fp8Group` per required
    /// `(world, width, activation_class)` bank, verified through the sealed
    /// role kit (`ling3/spark/kit.json`) before any module or weight loads.
    fn plan_ling_spark(
        catalog: &OfficialV41Catalog,
        config: &NativeExpertServiceConfig,
        banks: LingRankBanks,
    ) -> Result<Vec<Self>> {
        use cuteafd_core::expert_geometry::LingFixed64;
        use cuteafd_loader::formats::fp8_experts::Slicing;
        ensure!(config.fp8_package.is_none(), "Ling FP8 Spark experts load from the role kit beside PROGRAMS.json, not --fp8-package");
        ensure!(!cuteafd_core::spark_reply::requested().can_compress(), "Ling Spark class banks reply BF16 sums only");
        let tensors = catalog.fp8().context("Ling FP8 Spark worker requires FP8 expert tensors")?;
        config.spark_world()?;
        let capacity = config.capacity as usize;
        ensure!(
            (1..=LingFixed64::FP8_CAPACITY).contains(&capacity),
            "Ling FP8 Spark class banks serve at most {} rows, got {capacity}",
            LingFixed64::FP8_CAPACITY
        );
        let manifest = config.library.parent().context("native library directory")?.join("../share/PROGRAMS.json");
        let store = LingBankStore::open(&manifest, LingRoutedRole::Spark, &banks)?;
        let kit = banks.required().iter().map(|&key| store.fp8(key)).collect::<Result<Vec<_>>>()?;
        // SAFETY: authenticated kit images; opening reads static ABI without CUDA state.
        let packages = kit.iter().map(|bank| unsafe { Fp8Bank::open(bank) }).collect::<Result<Vec<_>>>()?;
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
        for ((bank, package), layers) in kit.into_iter().zip(packages).zip(by_bank) {
            ensure!(!layers.is_empty(), "unused Ling FP8 Spark class bank {:?}", bank.key());
            let info = &package.metadata().info;
            ensure!(
                info.wire_input && !info.nvfp4_input && info.validate_launch_capacity(LingFixed64::FP8_CAPACITY, 1).is_ok(),
                "Ling FP8 Spark bank {:?} lacks the fixed m{} FP8-K32 wire-input brick",
                bank.key(), LingFixed64::FP8_CAPACITY
            );
            let group_tensors = tensors.for_layer(layers[0])?;
            fp8::validate_checkpoint_contract(info, &group_tensors, &layers, config.world, config.rank, slicing)
                .with_context(|| format!("Ling FP8 Spark bank {:?}", bank.key()))?;
            let scratch = cuteafd_ffi::fp8_moe::fp8_slot_scratch_bytes(package.metadata().scratch_layout(), capacity)?;
            let io = super::backend::native_slot_io_bytes(info, false, capacity)?;
            // SAFETY: authenticated bank code loaded on the current worker device.
            let module = unsafe { package.module()? };
            groups.push(Self {
                tensors: group_tensors,
                layers,
                directory: bank.directory().to_path_buf(),
                bf16_directory: None,
                slicing,
                scratch,
                io,
                modules: Some(Fp8Modules::from_sealed(bank.directory(), module)),
            });
        }
        tracing::info!(rank = config.rank, banks = ?banks.required(), "Ling FP8 Spark class banks warmed");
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
        use cuteafd_loader::formats::fp8_experts::ExpertFormat;
        let tensors = catalog.fp8().context("native expert groups require checkpoint tensors")?;
        config.spark_world()?;
        let layers = config.resident_layers(catalog.routed_experts().layers)?;
        let mut groups = Vec::<Self>::new();
        for layer in layers {
            let tensors = tensors.for_layer(layer)?;
            let layers = vec![layer];
            tensors.slice(config.world)?;
            let directory = config.fp8_package.clone().unwrap_or_else(||
                fp8::package_directory(&config.library, config.world, tensors.format()));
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
                cuteafd_loader::plan::experts::spark_serving_recipe(&format!("{family}:{format}"),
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
            let policy = cuteafd_loader::families::ergo::replies::ErgoPartialPolicy::from_formats(
                cuteafd_core::spark_reply::requested(), cuteafd_loader::families::ergo::NativeSparkFormat::Exl3);
            let formats = [policy.prefill, policy.decode].map(|f|
                cuteafd_ffi::ergo::PartialFormat::from_reply_format(f.into()))
                .into_iter().collect::<Result<Vec<_>>>()?;
            if is_ergo_spark_grouped(catalog, config.world)? {
                cuteafd_ffi::ergo::Exl3RotPartial::validate_exports(programs, &formats)?;
                let directory = config.exl3_directory(catalog)?;
                let exports = config.exl3_exports(catalog.exl3().context("EXL3 worker needs its catalog")?.codebook());
                Exl3Worker::validate_exports(&directory, config.capacity, config.rank, exports)?;
                config.validate_exl3_residency(catalog, &directory)?;
                let modules = cuteafd_core::Exl3RowPolicy::active().capacities(config.capacity as usize)?
                    .into_iter().map(|capacity| {
                        // SAFETY: exports were validated above; no arenas or weights are allocated.
                        unsafe { Exl3Modules::load(library,
                            &exports.directory(&directory, capacity), Exl3Worker::input_format(config.model_admission.as_ref())?) }
                    }).collect::<Result<Vec<_>>>()?;
                return Ok(Self::Exl3(Some(modules)));
            }
            crate::shared::experts::exl3::ergo::ErgoRank::validate_exports(programs, config.world,
                config.capacity as usize, &formats)?;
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
                config.world,
                config.capacity as usize,
                merged_wave_rows,
            )?;
            return Ok(Self::ErgoMxfp4(programs));
        }
        if let Some(banks) = crate::shared::spark_topology::ling_spark_banks(catalog, config.world,
            &config.resident_layers(catalog.routed_experts().layers)?)? {
            let banks = banks.into_iter().nth(config.rank).context("Ling bank table has no such rank")?;
            if catalog.exl3().is_some() {
                return Ok(Self::LingExl3(LingModules::load(library, config, banks)?));
            }
            return Ok(Self::Fp8(Some(Fp8Group::plan_ling_spark(catalog, config, banks)?)));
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
                    config.capacity as usize, cuteafd_loader::plan::exlr8::residency::ExpertSet::Routed, 16,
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
                group.modules = Some(Fp8Modules::load(&group.directory, group.bf16_directory.as_deref(), &cuteafd_loader::plan::fp8_prefill::Policy::from_env().map_err(anyhow::Error::msg)?)?);
            }
            return Ok(Self::Fp8(Some(groups)));
        }
        if catalog.exl3().is_some() {
            let directory = config.exl3_directory(catalog)?;
            let exports = config.exl3_exports(catalog.exl3().context("EXL3 worker needs its catalog")?.codebook());
            Exl3Worker::validate_exports(&directory, config.capacity, config.rank, exports)?;
            config.validate_exl3_residency(catalog, &directory)?;
            let modules = cuteafd_core::Exl3RowPolicy::active().capacities(config.capacity as usize)?
                .into_iter().map(|capacity| {
                    // SAFETY: exports were validated above; no arenas or weights are allocated.
                    unsafe { Exl3Modules::load(library,
                        &exports.directory(&directory, capacity), Exl3Worker::input_format(config.model_admission.as_ref())?) }
                }).collect::<Result<Vec<_>>>()?;
            return Ok(Self::Exl3(Some(modules)));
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
    pub(super) fn ling_exl3(&mut self) -> Result<&mut LingModules<'a>> {
        match self { Self::LingExl3(modules) => Ok(modules),
            _ => anyhow::bail!("Ling EXL3 module owner/backend mismatch") }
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
}

#[cfg(test)]
mod tests {
    /// r5 witness: every Spark worker refused "Ergo MXFP4 needs its source-locked
    /// PROGRAMS.json" because the worker only resolved the table for EXL3 partial
    /// replies, compressed replies or EXLR8, and Ergo MXFP4 replies BF16 by default.
    #[test]
    fn ergo_mxfp4_workers_resolve_the_program_table_with_default_replies() -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        cuteafd_loader::plan::testing::write_ergo_mxfp4_snapshot(root.path());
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
        cuteafd_loader::plan::testing::write_ergo_mxfp4_snapshot(&snapshot);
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
            8192, 1024, 256, 8, 4096, 4, 7, 0, 2, 16, 4096, 0, 0, 0, 0, 0, 0, 1.0f32.to_bits(), 0,
        ];
        fixture.configure_fp8(&library, &words, &[1024, 4096, 0, 0, 0, 0, 0, 0])?;

        let mut config = crate::shared::experts::service::NativeExpertServiceConfig {
            attention: Default::default(),
            library: lib_dir.join("libnative.so"),
            exl3_aot_dir: None,
            exl3_schedule: Default::default(),
            fitq_prefill: Default::default(),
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
            encoder: None,
            audio_encoder: None,
        };

        // Exact package selection + metadata contract checks validate `fp8-ergo/tp4-w1024` and ReLU^2,
        // while `Fp8Group::plan` refuses serving admission until `ergo:mxfp4` is exported.
        let layer_tensors = catalog.fp8().context("Ergo MXFP4 tensors")?.for_layer(1)?;
        let default_dir = super::fp8::package_directory(&config.library, 4, layer_tensors.format());
        let (selected_dir, slicing) = super::fp8::exact_layout(&default_dir, &layer_tensors, 4, 0);
        assert_eq!(selected_dir, tp4_w1024);
        assert_eq!(slicing, cuteafd_loader::formats::fp8_experts::Slicing::Blocks(32));
        super::fp8::package_metadata(&tp4_w1024, &layer_tensors, &[1], 4, 0, slicing)?;

        let plan_err = format!("{:#}", super::Fp8Group::plan(&catalog, &config).err().context("unexported ergo:mxfp4 must fail serving plan")?);
        assert!(
            plan_err.contains("missing Spark package recipe") && plan_err.contains("ergo:mxfp4"),
            "expected unexported ergo:mxfp4 serving recipe refusal, got {plan_err}"
        );

        // Incompatible package activation (SiLU instead of ReLU^2) must be rejected by metadata check.
        words[0] = 7 | (2 << 8) | (1 << 16) | (1 << 24);
        fixture.configure_fp8(&library, &words, &[1024, 4096, 0, 0, 0, 0, 0, 0])?;
        assert!(super::fp8::package_metadata(&tp4_w1024, &layer_tensors, &[1], 4, 0, slicing).is_err());

        // Native E2 partial replies now exist, but a generic package never
        // substitutes for their actual source-locked native program table.
        words[0] = 7 | (2 << 8) | (5 << 16) | (1 << 24);
        fixture.configure_fp8(&library, &words, &[1024, 4096, 0, 0, 0, 0, 0, 0])?;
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

}
