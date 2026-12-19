//! Ling routed class banks: which authenticated native package serves a bank
//! key and what that package must implement. Banks come only from the role
//! kit ([`LingKit`]): DSOs are loaded through [`LingBank::open_library`] (the
//! sealed image the class query checked is the one that executes) and every
//! manifest or asset byte comes from [`LingBank::read_verified`].
use super::exl3::execution::Exl3SealedExport;
use anyhow::{ensure, Context, Result};
use cuteafd_core::ExpertGeometry;
use cuteafd_ffi::{fp8_moe::{Fp8MoeActivation, Fp8MoeInfo, Fp8MoeMetadata, Fp8MoeModule, Fp8MoeWeights},
    SealedLibrary};
use cuteafd_loader_ling3::{families::ling3::kit::LingBank, families::ling3::kit::LingKit, families::ling3::routed::LingBankKey, families::ling3::routed::LingRoutedClass, families::ling3::routed::LingRoutedFormat, families::ling3::routed::LingRoutedRole, plan::experts::ling::LingRankBanks};
use std::path::Path;

/// The EXL3 export manifest every Ling bank installs.
const EXL3_MANIFEST: &str = "v41_exl3.json";

#[derive(Debug, thiserror::Error)]
pub enum LingBankError {
    #[error("Ling bank {0:?} is not a package of the requested format")]
    Format(LingBankKey),
    #[error("Ling FP8 package activation {activation:?} with limit {limit} is neither once0 (FP32-once, +0) \
        nor post10 (post-SiLU FP32 clamp 10)")]
    Fp8Class { activation: Fp8MoeActivation, limit: f32 },
    #[error("Ling EXL3 package activation {activation:?} with limit {limit:?} is neither once0 (silu, no limit) \
        nor post10 (silu_post_clamp, 10)")]
    Exl3Class { activation: Option<String>, limit: Option<f64> },
    #[error("Ling {role:?} bank packages differ in weight layout; only the activation class may differ")]
    Layout { role: LingRoutedRole },
    #[error("Ling {format:?} package does not implement the official Ling expert geometry: {detail}")]
    Geometry { format: LingRoutedFormat, detail: String },
}

/// One rank's authenticated class banks.
#[derive(Debug)]
pub struct LingBankStore {
    kit: LingKit,
}

impl LingBankStore {
    /// Open the role kit beside `manifest` (`PROGRAMS.json`) for one rank's
    /// bank table; only the banks it requires are authenticated.
    pub fn open(manifest: &Path, role: LingRoutedRole, banks: &LingRankBanks) -> Result<Self> {
        Ok(Self { kit: LingKit::open(manifest, role, banks)? })
    }

    pub fn kit(&self) -> &LingKit { &self.kit }

    pub fn fp8(&self, key: LingBankKey) -> Result<&LingBank> {
        ensure!(key.format() == LingRoutedFormat::Fp8, LingBankError::Format(key));
        self.kit.bank(key)
    }

    /// The bank's m80 decode export.
    pub fn exl3(&self, key: LingBankKey) -> Result<&LingBank> {
        ensure!(key.format() == LingRoutedFormat::Exl3K45Mul1, LingBankError::Format(key));
        self.kit.bank(key)
    }
}

/// One FP8 bank's native image, opened once: static metadata comes from the
/// same image the module later executes.
pub struct Fp8Bank {
    image: Fp8Image,
    metadata: Fp8MoeMetadata,
}

enum Fp8Image {
    Sealed(SealedLibrary),
    /// Test fixtures configure an already loaded fake DSO by path.
    #[cfg(any(test, feature = "test-support"))]
    Directory(std::path::PathBuf),
}

impl Fp8Bank {
    /// Authenticate and load the bank's main DSO (its class words checked on
    /// that image), then read its static ABI. Creates no CUDA state.
    ///
    /// # Safety
    /// As [`LingBank::open_library`]: the kit is bound to trusted provenance.
    pub unsafe fn open(bank: &LingBank) -> Result<Self> {
        ensure!(bank.key().format() == LingRoutedFormat::Fp8, LingBankError::Format(bank.key()));
        // SAFETY: forwarded trusted-kit contract.
        let library = unsafe { bank.open_library(bank.library())? };
        // SAFETY: the authenticated image implements the static package ABI.
        let metadata = unsafe { Fp8MoeMetadata::from_sealed_library(&library) }
            .with_context(|| format!("Ling FP8 bank {}", bank.directory().display()))?;
        Ok(Self { image: Fp8Image::Sealed(library), metadata })
    }

    /// # Safety
    /// As `Fp8MoeMetadata::read`.
    #[cfg(any(test, feature = "test-support"))]
    pub unsafe fn directory(directory: &Path) -> Result<Self> {
        // SAFETY: forwarded caller contract.
        let metadata = unsafe { Fp8MoeMetadata::read(directory)? };
        Ok(Self { image: Fp8Image::Directory(directory.to_path_buf()), metadata })
    }

    pub fn metadata(&self) -> &Fp8MoeMetadata { &self.metadata }

    /// Create the module on the image its metadata came from.
    ///
    /// # Safety
    /// As `Fp8MoeModule::load`: the owner's device is current and every stream
    /// using the module drains before it drops.
    pub unsafe fn module(self) -> Result<Fp8MoeModule> {
        let module = match self.image {
            // SAFETY: forwarded caller contract.
            Fp8Image::Sealed(library) => unsafe { Fp8MoeModule::from_sealed_library(library)? },
            #[cfg(any(test, feature = "test-support"))]
            // SAFETY: forwarded caller contract.
            Fp8Image::Directory(directory) => unsafe { Fp8MoeModule::load(&directory)? },
        };
        ensure!(module.info() == &self.metadata.info, "Ling FP8 bank changed between admission and load");
        Ok(module)
    }
}

impl Exl3SealedExport for LingBank {
    fn label(&self) -> &Path { self.directory() }

    fn read(&self, name: &str) -> Result<Vec<u8>> { self.read_verified(name) }

    unsafe fn open(&self, name: &str) -> Result<SealedLibrary> {
        // SAFETY: forwarded trusted-kit contract.
        unsafe { self.open_library(name) }
    }

    fn geometry(&self) -> ExpertGeometry { LingBank::geometry(self) }
}

/// A bank's EXL3 export manifest, parsed from its authenticated bytes.
pub fn exl3_manifest(bank: &LingBank) -> Result<serde_json::Value> {
    ensure!(bank.key().format() == LingRoutedFormat::Exl3K45Mul1, LingBankError::Format(bank.key()));
    serde_json::from_slice(&bank.read_verified(EXL3_MANIFEST)?)
        .with_context(|| format!("Ling EXL3 bank {}", bank.directory().display()))
}

/// The bank an installed FP8 package actually implements, from its static ABI
/// (TP degree, slice and activation class), never from its path.
pub fn fp8_bank_key(info: &Fp8MoeInfo, role: LingRoutedRole) -> Result<LingBankKey> {
    let class = match (info.activation, info.swiglu_limit) {
        (Fp8MoeActivation::SiluFp32Once, limit) if limit.to_bits() == 0 => LingRoutedClass::Once0,
        (Fp8MoeActivation::SiluPostClampFp32Product, limit) if limit == 10.0 => LingRoutedClass::Post10,
        (activation, limit) => return Err(LingBankError::Fp8Class { activation, limit }.into()),
    };
    let geometry = class.expert_geometry();
    ensure!((info.hidden, info.experts, info.topk, info.intermediate) == (geometry.hidden as usize,
            geometry.experts as usize, geometry.topk as usize, geometry.intermediate as usize)
        && info.weights == Fp8MoeWeights::Fp8 && !info.nvfp4_input
        && info.swiglu_alpha == 1.0 && info.swiglu_beta == 0.0,
        LingBankError::Geometry { format: LingRoutedFormat::Fp8, detail: format!("{info:?}") });
    LingBankKey::from_parts(role, LingRoutedFormat::Fp8, info.tp, info.slice, class)
}

/// Check the opened packages against the rank's required bank table before
/// allocating: same order, same keys, one weight layout. The slice width is part
/// of each key: an uneven split (1280 over 4 ranks is 384/384/256/256, rotated
/// by layer) gives one rank banks of two widths.
pub fn verify_fp8_banks(required: &[LingBankKey], infos: &[&Fp8MoeInfo], role: LingRoutedRole)
    -> Result<()> {
    let bound = infos.iter().map(|info| fp8_bank_key(info, role)).collect::<Result<Vec<_>>>()?;
    ensure!(bound == required, "Ling FP8 banks {bound:?} differ from the rank's required banks {required:?}");
    let first = infos.first().context("Ling rank has no FP8 banks")?;
    for info in infos {
        ensure!(info.hidden == first.hidden && info.experts == first.experts
            && info.topk == first.topk && info.intermediate == first.intermediate && info.tp == first.tp
            && info.wire_input == first.wire_input && info.nvfp4_input == first.nvfp4_input
            && info.weights == first.weights && info.projection == first.projection
            && info.scale_convention == first.scale_convention,
            LingBankError::Layout { role });
    }
    Ok(())
}

/// The bank an installed EXL3 program implements for `role`, from its manifest.
/// `world` comes from the installed layout: EXL3 manifests record width only.
pub fn exl3_bank_key_for_role(
    manifest: &serde_json::Value,
    role: LingRoutedRole,
    world: usize,
    capacity: usize,
) -> Result<LingBankKey> {
    let activation = manifest.get("activation").and_then(|value| value.as_str());
    let limit = manifest.get("swiglu_limit").and_then(|value| value.as_f64());
    let class = match (activation, limit) {
        (Some("silu") | None, None) => LingRoutedClass::Once0,
        (Some("silu_post_clamp"), Some(limit)) if limit == 10.0 => LingRoutedClass::Post10,
        (activation, limit) => return Err(LingBankError::Exl3Class {
            activation: activation.map(str::to_owned), limit }.into()),
    };
    let field = |name: &str| manifest.get(name).and_then(|value| value.as_u64()).map(|value| value as usize);
    let expected = class.expert_geometry();
    let decode = capacity == cuteafd_core::expert_geometry::LingFixed64::EXL3_CAPACITY;
    let prefill = role == LingRoutedRole::Spark
        && capacity == cuteafd_loader_ling3::families::ling3::kit::SPARK_PREFILL_CAPACITY as usize;
    let geometry = (field("hidden"), field("experts"), field("top_k"), field("capacity"));
    ensure!(geometry == (Some(expected.hidden as usize), Some(expected.experts as usize),
            Some(expected.topk as usize), Some(capacity))
        && manifest.get("decode_capacity").and_then(|value| value.as_bool()) == Some(decode)
        && (decode || (prefill && manifest["warp_specialized"] == true && field("route_block") == Some(64)))
        && matches!(manifest.get("input_format").and_then(|value| value.as_str()), None | Some("bf16"))
        && manifest.get("output_dtype").and_then(|value| value.as_str()) == Some("bf16")
        && manifest.get("row_addresses").and_then(|value| value.as_bool()) != Some(true),
        LingBankError::Geometry { format: LingRoutedFormat::Exl3K45Mul1,
            detail: format!("{geometry:?} (m{capacity} BF16 export required)") });
    let width = field("intermediate").context("Ling EXL3 export lacks its width")?;
    LingBankKey::from_parts(role, LingRoutedFormat::Exl3K45Mul1, world, width, class)
}

/// The Spark bank an installed EXL3 program implements, from its manifest.
pub fn exl3_bank_key(manifest: &serde_json::Value, world: usize, capacity: usize) -> Result<LingBankKey> {
    exl3_bank_key_for_role(manifest, LingRoutedRole::Spark, world, capacity)
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use cuteafd_ffi::fp8_moe::{Fp8MoeProjection, Fp8MoeScaleConvention};
    use cuteafd_loader_ling3::{families::ling3::Ling3Config, plan::experts::ling::ling_bank_recipe, plan::experts::ling::LingHome, plan::experts::ling::LingRankBanks};

    pub fn official() -> Ling3Config {
        Ling3Config::from_hf(&serde_json::from_str(include_str!("../../../../cuteafd-loader/src/families/ling3/fixtures/config.json")).unwrap()).unwrap()
    }

    /// Every rank's bank table of a home that owns every routed layer.
    fn all_rank_banks(role: LingRoutedRole, format: LingRoutedFormat, world: usize) -> Vec<LingRankBanks> {
        let cfg = official();
        let layers = cfg.routed_layers();
        let home = LingHome { world, layers: &layers };
        let recipe = match role {
            LingRoutedRole::Rtx => ling_bank_recipe(&cfg, format, home, LingHome::default()),
            LingRoutedRole::Spark => ling_bank_recipe(&cfg, format, LingHome::default(), home),
        }.unwrap();
        recipe.ranks(role).to_vec()
    }

    /// The rank-0 bank table of a home that owns every routed layer.
    pub fn all_layers(role: LingRoutedRole, format: LingRoutedFormat, world: usize) -> LingRankBanks {
        let cfg = official();
        let layers = cfg.routed_layers();
        let home = LingHome { world, layers: &layers };
        let recipe = match role {
            LingRoutedRole::Rtx => ling_bank_recipe(&cfg, format, home, LingHome::default()),
            LingRoutedRole::Spark => ling_bank_recipe(&cfg, format, LingHome::default(), home),
        }.unwrap();
        recipe.ranks(role)[0].clone()
    }

    pub fn fp8_info(class: LingRoutedClass, tp: usize, slice: usize) -> Fp8MoeInfo {
        let (activation, limit) = match class {
            LingRoutedClass::Once0 => (Fp8MoeActivation::SiluFp32Once, 0.0),
            LingRoutedClass::Post10 => (Fp8MoeActivation::SiluPostClampFp32Product, 10.0),
        };
        let geometry = class.expert_geometry();
        Fp8MoeInfo { hidden: geometry.hidden as usize, slice, experts: geometry.experts as usize,
            topk: geometry.topk as usize, intermediate: geometry.intermediate as usize, tp,
            wire_input: false, nvfp4_input: false, swiglu_limit: limit, swiglu_alpha: 1.0, swiglu_beta: 0.0,
            activation, projection: Fp8MoeProjection::Bf16, capacities: vec![1, 64],
            weights: Fp8MoeWeights::Fp8, scale_convention: Fp8MoeScaleConvention::Multiplier }
    }

    #[test]
    fn fp8_spark_ranks_of_an_uneven_split_bind_banks_of_both_widths() {
        for world in [3, 4, 6] {
            for (rank, banks) in all_rank_banks(LingRoutedRole::Spark, LingRoutedFormat::Fp8, world).iter().enumerate() {
                let infos = banks.required().iter().map(|key| fp8_info(key.class(), world, key.width()))
                    .collect::<Vec<_>>();
                verify_fp8_banks(banks.required(), &infos.iter().collect::<Vec<_>>(), LingRoutedRole::Spark)
                    .unwrap_or_else(|error| panic!("world {world} rank {rank}: {error:#}"));
            }
        }
        let widths = all_rank_banks(LingRoutedRole::Spark, LingRoutedFormat::Fp8, 4)[0].required().iter()
            .map(|key| key.width()).collect::<std::collections::BTreeSet<_>>();
        assert_eq!(widths.len(), 2, "1280 over 4 Spark ranks rotates two widths through each rank");
    }

    #[test]
    fn fp8_banks_bind_both_classes_in_table_order_and_refuse_aliases() {
        use LingRoutedClass::{Once0, Post10};
        let banks = all_layers(LingRoutedRole::Rtx, LingRoutedFormat::Fp8, 1);
        let (once, post) = (fp8_info(Once0, 1, 1280), fp8_info(Post10, 1, 1280));
        verify_fp8_banks(banks.required(), &[&once, &post], LingRoutedRole::Rtx).unwrap();
        // Swapped classes, a missing class, a duplicated class.
        for infos in [vec![&post, &once], vec![&once], vec![&post], vec![&once, &once]] {
            assert!(verify_fp8_banks(banks.required(), &infos, LingRoutedRole::Rtx).is_err());
        }
        // A TP2 width alias of the same class, a Spark-role table, a wrong limit sign or value.
        let half = fp8_info(Post10, 2, 640);
        assert!(verify_fp8_banks(banks.required(), &[&once, &half], LingRoutedRole::Rtx).is_err());
        assert!(verify_fp8_banks(banks.required(), &[&once, &post], LingRoutedRole::Spark).is_err());
        let mut negative = once.clone();
        negative.swiglu_limit = -0.0;
        assert!(matches!(fp8_bank_key(&negative, LingRoutedRole::Rtx).unwrap_err().downcast_ref(),
            Some(LingBankError::Fp8Class { .. })));
        let mut seven = post.clone();
        seven.swiglu_limit = 7.0;
        assert!(fp8_bank_key(&seven, LingRoutedRole::Rtx).is_err());
        // Pre-SiLU BF16 clamp masquerading as post10.
        let mut pre = post.clone();
        pre.activation = Fp8MoeActivation::SiluBf16Product;
        assert!(fp8_bank_key(&pre, LingRoutedRole::Rtx).is_err());
        // Packages of one rank share one weight layout.
        let mut wire = post.clone();
        wire.wire_input = true;
        assert!(matches!(verify_fp8_banks(banks.required(), &[&once, &wire], LingRoutedRole::Rtx)
            .unwrap_err().downcast_ref(), Some(LingBankError::Layout { .. })));
        let mut experts = post;
        experts.experts = 256;
        assert!(matches!(fp8_bank_key(&experts, LingRoutedRole::Rtx).unwrap_err().downcast_ref(),
            Some(LingBankError::Geometry { .. })));
    }

    /// The fields of a fixed m80 class export manifest the bank key binds.
    pub fn export_manifest(class: LingRoutedClass, width: usize) -> serde_json::Value {
        let geometry = class.expert_geometry();
        let (activation, limit) = match class {
            LingRoutedClass::Once0 => ("silu", None),
            LingRoutedClass::Post10 => ("silu_post_clamp", Some(10.0)),
        };
        serde_json::json!({"hidden": geometry.hidden, "experts": geometry.experts, "top_k": geometry.topk, "capacity": 80,
            "decode_capacity": true, "input_format": "bf16", "output_dtype": "bf16", "intermediate": width,
            "activation": activation, "swiglu_limit": limit})
    }

    #[test]
    fn exl3_bank_keys_come_from_the_installed_fixed_m80_manifest() {
        use LingRoutedClass::{Once0, Post10};
        let banks = all_layers(LingRoutedRole::Spark, LingRoutedFormat::Exl3K45Mul1, 6);
        let keys = banks.required().iter().map(|key| exl3_bank_key(
            &export_manifest(key.class(), key.width()), 6, 80).unwrap()).collect::<Vec<_>>();
        assert_eq!(keys, banks.required());
        assert_eq!(exl3_bank_key(&export_manifest(Once0, 256), 6, 80).unwrap().class(), Once0);
        assert_eq!(exl3_bank_key(&export_manifest(Post10, 256), 6, 80).unwrap().class(), Post10);
        // once0 must not carry a limit; post10 must; neither may be pre-clamp or a ladder export.
        for (key, value) in [("swiglu_limit", serde_json::json!(10.0)), ("activation", serde_json::json!("silu_clamp")),
            ("capacity", serde_json::json!(128)), ("decode_capacity", serde_json::json!(false)),
            ("input_format", serde_json::json!("fp8_e4m3_ue8m0_k32")), ("output_dtype", serde_json::json!("fp32")),
            ("row_addresses", serde_json::json!(true)), ("hidden", serde_json::json!(5120))] {
            let mut manifest = export_manifest(Once0, 256);
            manifest[key] = value;
            assert!(exl3_bank_key(&manifest, 6, 80).is_err(), "{key}");
        }
        let mut prefill = export_manifest(Post10, 256);
        prefill["capacity"] = 2752.into();
        prefill["decode_capacity"] = false.into();
        prefill["route_block"] = 64.into();
        prefill["warp_specialized"] = true.into();
        assert_eq!(exl3_bank_key(&prefill, 6, 2752).unwrap().class(), Post10);
        assert!(exl3_bank_key(&prefill, 6, 80).is_err());
        prefill["decode_capacity"] = true.into();
        assert!(exl3_bank_key(&prefill, 6, 2752).is_err());
        let mut unlimited = export_manifest(Post10, 256);
        unlimited["swiglu_limit"] = serde_json::Value::Null;
        assert!(exl3_bank_key(&unlimited, 6, 80).is_err());
    }

    /// One role kit written by the loader's fixture writer beside a
    /// `PROGRAMS.json`, holding every bank `banks` requires. EXL3 banks carry
    /// a parseable m80 export manifest; every other file is placeholder bytes.
    pub struct Kit { _root: tempfile::TempDir, pub manifest: std::path::PathBuf }

    pub fn write_kit(role: LingRoutedRole, banks: &LingRankBanks) -> Kit {
        let root = tempfile::tempdir().unwrap();
        let manifest = root.path().join("PROGRAMS.json");
        let content = |key: LingBankKey, name: &str| (name == EXL3_MANIFEST)
            .then(|| serde_json::to_vec(&export_manifest(key.class(), key.width())).unwrap());
        cuteafd_loader_ling3::families::ling3::kit::fixture::write_role_kit(&manifest, role,
            &banks.required().iter().copied().collect(), &content);
        Kit { _root: root, manifest }
    }

    /// [`write_kit`] with every Spark bank's decode and wide program, whose manifests carry `buffers`
    /// (by width, then capacity) as the exporter lays them out.
    pub(crate) fn write_spark_programs(banks: &LingRankBanks, buffers: &serde_json::Value) -> Kit {
        let root = tempfile::tempdir().unwrap();
        let manifest = root.path().join("PROGRAMS.json");
        cuteafd_loader_ling3::families::ling3::kit::fixture::write_spark_programs(&manifest,
            &banks.required().iter().copied().collect(), &|key, capacity, name| (name == EXL3_MANIFEST).then(|| {
                let mut value = export_manifest(key.class(), key.width());
                let layout = &buffers[key.width().to_string()][capacity.to_string()];
                value["buffers"] = layout["buffers"].clone();
                value["trellis_lut"] = layout["trellis_lut"].clone();
                if capacity > 80 {
                    value["capacity"] = capacity.into();
                    value["decode_capacity"] = false.into();
                    value["route_block"] = 64.into();
                    value["warp_specialized"] = true.into();
                }
                serde_json::to_vec(&value).unwrap()
            }));
        Kit { _root: root, manifest }
    }

    #[test]
    fn rtx_fp8_kit_selects_once0_through_63_and_post10_from_64() {
        use LingRoutedClass::{Once0, Post10};
        let banks = all_layers(LingRoutedRole::Rtx, LingRoutedFormat::Fp8, 1);
        let kit = write_kit(LingRoutedRole::Rtx, &banks);
        let store = LingBankStore::open(&kit.manifest, LingRoutedRole::Rtx, &banks).unwrap();
        assert_eq!(banks.required().len(), 2);
        for (layer, class) in [(4, Once0), (63, Once0), (64, Post10), (71, Post10)] {
            let key = banks.layer(layer).unwrap().key;
            let bank = store.fp8(key).unwrap();
            assert_eq!((bank.key(), key.class()), (key, class), "{layer}");
            assert_eq!(bank.geometry(), class.expert_geometry());
            assert_eq!(bank.library(), "libcuteafd_fp8moe.so");
            assert!(bank.directory().ends_with(key.artifact_directory()));
            assert!(matches!(store.exl3(key).unwrap_err().downcast_ref(), Some(LingBankError::Format(_))));
            assert!(exl3_manifest(bank).is_err(), "an FP8 bank has no EXL3 export");
        }
        // A key this rank does not require was never authenticated.
        let half = LingBankKey::from_parts(LingRoutedRole::Rtx, LingRoutedFormat::Fp8, 2, 640, Once0).unwrap();
        assert!(store.fp8(half).is_err());
        // The wrong role's kit does not open for this table.
        assert!(LingBankStore::open(&kit.manifest, LingRoutedRole::Spark, &banks).is_err());
        // DSO bytes substituted after the kit opened are refused before any dlopen.
        let bank = store.fp8(banks.required()[1]).unwrap();
        std::fs::write(bank.directory().join(bank.library()), b"substituted").unwrap();
        // SAFETY: the substituted bytes fail authentication before loading.
        let error = unsafe { Fp8Bank::open(bank) }.err().unwrap();
        let chain = format!("{error:#}");
        assert!(chain.contains("SHA256") && !chain.contains("load sealed"), "{chain}");
    }

    #[test]
    fn spark_exl3_kit_binds_each_class_bank_from_its_verified_m80_manifest() {
        use LingRoutedClass::{Once0, Post10};
        let banks = all_layers(LingRoutedRole::Spark, LingRoutedFormat::Exl3K45Mul1, 6);
        let kit = write_kit(LingRoutedRole::Spark, &banks);
        let store = LingBankStore::open(&kit.manifest, LingRoutedRole::Spark, &banks).unwrap();
        let bound = banks.required().iter().map(|&key| {
            let bank = store.exl3(key).unwrap();
            assert!(bank.directory().ends_with(format!("{}/m80", key.directory())));
            assert_eq!(Exl3SealedExport::geometry(bank), key.class().expert_geometry());
            assert!(matches!(store.fp8(key).unwrap_err().downcast_ref(), Some(LingBankError::Format(_))));
            exl3_bank_key(&exl3_manifest(bank).unwrap(), 6, 80).unwrap()
        }).collect::<Vec<_>>();
        banks.verify_bound(&bound).unwrap();
        for (layer, class) in [(63, Once0), (64, Post10)] {
            let key = banks.layer(layer).unwrap().key;
            assert_eq!(store.exl3(key).unwrap().geometry(), class.expert_geometry(), "{layer}");
        }
        // Every asset an EXL3 module parses is served as authenticated bytes.
        let bank = store.exl3(banks.required()[0]).unwrap();
        for name in ["v41_exl3.json", "trellis_lut.bin", "routes/v41_exl3_routes.json"] {
            assert_eq!(Exl3SealedExport::read(bank, name).unwrap(), std::fs::read(bank.directory().join(name)).unwrap());
        }
        assert!(Exl3SealedExport::read(bank, "unlisted.json").is_err());
        // A manifest substituted after the kit opened is never parsed.
        std::fs::write(bank.directory().join(EXL3_MANIFEST),
            serde_json::to_vec(&export_manifest(Post10, bank.key().width())).unwrap()).unwrap();
        assert!(exl3_manifest(bank).is_err());
        // SAFETY: the substituted routes image fails authentication before loading.
        std::fs::write(bank.directory().join("routes/libv41_exl3_routes.so"), b"substituted").unwrap();
        let error = unsafe { Exl3SealedExport::open(bank, "routes/libv41_exl3_routes.so") }.err().unwrap();
        assert!(format!("{error:#}").contains("SHA256"), "{error:#}");
    }
}
