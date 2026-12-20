//! CPU-only package requirements. Neither catalog membership nor a matching
//! bank table authenticates binaries or authorizes serving.
use cuteafd_loader_placement::plan::Checkpoint;
use crate::plan::families::ling3::{RoutedCatalogFormat, routed_catalog_contract};
use crate::{families::ling3::Ling3Config, families::ling3::routed::LingBankKey, families::ling3::routed::LingLayerSlice, families::ling3::routed::LingRoutedFormat, families::ling3::routed::LingRoutedRole};
use anyhow::{Result, ensure};
use std::collections::{BTreeMap, BTreeSet};

/// A validated class-bank capability. Keep format detection and bank planning
/// tied to the same routed metadata for coordinator admission and Spark loading.
#[derive(Clone, Copy)]
pub struct LingRoutedCatalog<'a> {
    meta: &'a cuteafd_loader_placement::family_options::LingRoutedMeta,
    format: LingRoutedFormat,
}

impl<'a> LingRoutedCatalog<'a> {
    pub fn from_catalog(catalog: &'a cuteafd_loader_placement::OfficialV41Catalog) -> Option<Self> {
        if let Some(meta) = catalog.exl3().and_then(|manifest| manifest.ling3()) {
            Some(Self { meta, format: LingRoutedFormat::Exl3K45Mul1 })
        } else {
            catalog.fp8()?.ling3().map(|meta| Self { meta, format: LingRoutedFormat::Fp8 })
        }
    }

    pub fn format(self) -> LingRoutedFormat { self.format }

    pub fn spark_banks(self, world: usize, layers: &[usize]) -> Result<Vec<LingRankBanks>> {
        ling_rank_banks_meta(self.meta, LingRoutedRole::Spark, self.format, world, layers)
    }
}

/// One placement's absolute target layers. An absent home has world zero.
#[derive(Debug, Clone, Copy, Default)]
pub struct LingHome<'a> {
    pub world: usize,
    pub layers: &'a [usize],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LingLayerBinding {
    pub slice: LingLayerSlice,
    pub key: LingBankKey,
    pub bank_index: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LingRankBanks {
    layers: BTreeMap<usize, LingLayerBinding>,
    required: Vec<LingBankKey>,
}

impl LingRankBanks {
    pub fn layer(&self, layer: usize) -> Option<&LingLayerBinding> {
        self.layers.get(&layer)
    }

    /// Every bound absolute layer of this rank, ascending.
    pub fn layers(&self) -> impl Iterator<Item = (usize, &LingLayerBinding)> + '_ {
        self.layers.iter().map(|(&layer, binding)| (layer, binding))
    }

    /// Sorted unique keys in bank_index order. A bank can serve several
    /// layers with distinct source offsets.
    pub fn required(&self) -> &[LingBankKey] {
        &self.required
    }

    /// A store or role manifest may also contain other ranks' packages.
    pub fn verify_coverage(&self, available: &BTreeSet<LingBankKey>) -> Result<()> {
        for key in &self.required {
            ensure!(available.contains(key), "missing Ling bank {key:?}");
        }
        Ok(())
    }

    /// Check the actual table before allocating the rank owner. Never sort or
    /// deduplicate here: each layer will address its recorded bank_index.
    pub fn verify_bound(&self, bound: &[LingBankKey]) -> Result<()> {
        ensure!(
            bound == self.required,
            "Ling rank banks {bound:?} differ from {:?}",
            self.required
        );
        Ok(())
    }
}

/// The coordinator's bank of the NextN layer, outside the target homes' partition.
pub fn ling_nextn_banks(cfg: &Ling3Config) -> Result<LingRankBanks> {
    let slice = crate::families::ling3::routed::nextn_slice(cfg)?;
    let key = LingBankKey::new(slice, LingRoutedRole::Rtx, LingRoutedFormat::Fp8);
    Ok(LingRankBanks {
        layers: BTreeMap::from([(slice.layer, LingLayerBinding { slice, key, bank_index: 0 })]),
        required: vec![key],
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LingLayerBankRecipe {
    rtx: Vec<LingRankBanks>,
    spark: Vec<LingRankBanks>,
}

impl LingLayerBankRecipe {
    pub fn ranks(&self, role: LingRoutedRole) -> &[LingRankBanks] {
        match role {
            LingRoutedRole::Rtx => &self.rtx,
            LingRoutedRole::Spark => &self.spark,
        }
    }
}

pub fn checkpoint_ling_bank_recipe(
    checkpoint: &Checkpoint,
    rtx: LingHome<'_>,
    spark: LingHome<'_>,
) -> Result<LingLayerBankRecipe> {
    let (_, format, _) = routed_catalog_contract(checkpoint)?;
    let format = match format {
        RoutedCatalogFormat::Fp8 => LingRoutedFormat::Fp8,
        RoutedCatalogFormat::Exl3K4 => LingRoutedFormat::Exl3K45Mul1,
    };
    let cfg = Ling3Config::from_hf(&checkpoint.config)?;
    ling_bank_recipe(&cfg, format, rtx, spark)
}

/// Per-rank bank tables for one home (`role`) hosting a strictly increasing subset
/// of target routed layers (`layers`), without requiring the other home's layer set,
/// over pre-extracted [`cuteafd_loader_placement::family_options::LingRoutedMeta`].
pub fn ling_rank_banks_meta(
    cfg: &cuteafd_loader_placement::family_options::LingRoutedMeta,
    role: LingRoutedRole,
    format: LingRoutedFormat,
    world: usize,
    layers: &[usize],
) -> Result<Vec<LingRankBanks>> {
    ensure!(
        (cfg.hidden, cfg.experts, cfg.topk, cfg.moe_intermediate) == (4096, 512, 8, 1280),
        "Ling packages require hidden=4096 experts=512 topk=8 moe_intermediate=1280"
    );
    let max_world = match role {
        LingRoutedRole::Rtx => 2,
        LingRoutedRole::Spark => 8,
    };
    ensure!(
        world <= max_world && (world == 0) == layers.is_empty(),
        "invalid Ling {role:?} world or empty assignment"
    );
    ensure!(
        layers.windows(2).all(|pair| pair[0] < pair[1]),
        "Ling {role:?} layers must be strictly increasing"
    );
    for &layer in layers {
        ensure!(
            cfg.is_moe(layer) && layer < cfg.layers,
            "Ling {role:?} layer {layer} is not a target routed layer"
        );
    }
    (0..world)
        .map(|rank| {
            let mut bound = BTreeMap::new();
            let mut required = Vec::new();
            for &layer in layers {
                let slice = LingLayerSlice::from_meta(cfg, layer, world, rank)?;
                let key = LingBankKey::new(slice, role, format);
                required.push(key);
                bound.insert(
                    layer,
                    LingLayerBinding {
                        slice,
                        key,
                        bank_index: 0,
                    },
                );
            }
            required.sort_unstable();
            required.dedup();
            for binding in bound.values_mut() {
                binding.bank_index = required.binary_search(&binding.key).expect("collected layer key");
            }
            Ok(LingRankBanks { layers: bound, required })
        })
        .collect()
}

/// [`checkpoint_ling_bank_recipe`] over an already parsed config.
pub fn ling_bank_recipe(
    cfg: &Ling3Config,
    format: LingRoutedFormat,
    rtx: LingHome<'_>,
    spark: LingHome<'_>,
) -> Result<LingLayerBankRecipe> {
    ling_bank_recipe_meta(&cfg.routed_meta(), format, rtx, spark)
}

pub fn ling_bank_recipe_meta(
    cfg: &cuteafd_loader_placement::family_options::LingRoutedMeta,
    format: LingRoutedFormat,
    rtx: LingHome<'_>,
    spark: LingHome<'_>,
) -> Result<LingLayerBankRecipe> {
    let rtx_ranks = ling_rank_banks_meta(cfg, LingRoutedRole::Rtx, format, rtx.world, rtx.layers)?;
    let spark_ranks = ling_rank_banks_meta(cfg, LingRoutedRole::Spark, format, spark.world, spark.layers)?;
    // Preserve duplicates so an overlap cannot mask a missing layer.
    let mut assigned = [rtx.layers, spark.layers].concat();
    assigned.sort_unstable();
    ensure!(
        assigned == cfg.routed_layers(),
        "Ling homes must partition routed target layers"
    );
    Ok(LingLayerBankRecipe {
        rtx: rtx_ranks,
        spark: spark_ranks,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{families::ling3::routed::LingRoutedClass::Once0, families::ling3::routed::LingRoutedClass::Post10, families::ling3::routed::LingRoutedFormat::Exl3K45Mul1, families::ling3::routed::LingRoutedFormat::Fp8, families::ling3::routed::LingRoutedRole::Rtx, families::ling3::routed::LingRoutedRole::Spark};

    fn official() -> Ling3Config {
        Ling3Config::from_hf(&serde_json::from_str(include_str!("../../../../cuteafd-loader/src/families/ling3/fixtures/config.json")).unwrap())
            .unwrap()
    }

    fn home(world: usize, layers: &[usize]) -> LingHome<'_> {
        LingHome { world, layers }
    }

    #[test]
    fn sparse_homes_preserve_absolute_layer_rotation_and_classes() {
        let cfg = official();
        let (local, remote): (Vec<_>, Vec<_>) = cfg.routed_layers().into_iter().partition(|layer| layer % 3 == 2);
        for format in [Exl3K45Mul1, Fp8] {
            for world in 1..=8 {
                let rtx = home(1 + world % 2, &local);
                let spark = home(world, &remote);
                let plan = ling_bank_recipe(&cfg, format, rtx, spark).unwrap();
                for (role, assignment) in [(Rtx, rtx), (Spark, spark)] {
                    assert_eq!(plan.ranks(role).len(), assignment.world);
                    for (rank, banks) in plan.ranks(role).iter().enumerate() {
                        assert!(banks.required().windows(2).all(|pair| pair[0] < pair[1]));
                        for layer in cfg.routed_layers() {
                            if !assignment.layers.contains(&layer) {
                                assert!(banks.layer(layer).is_none());
                                continue;
                            }
                            let binding = banks.layer(layer).unwrap();
                            let slice = crate::families::ling3::routed::layer_slice(&cfg, layer, assignment.world, rank).unwrap();
                            assert_eq!(binding.slice, slice);
                            let key = banks.required()[binding.bank_index];
                            assert_eq!(key, binding.key);
                            assert_eq!(
                                (key.role(), key.format(), key.world(), key.width()),
                                (role, format, assignment.world, slice.width)
                            );
                            assert_eq!(key.class(), if layer < 64 { Once0 } else { Post10 });
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn nextn_is_one_whole_fp8_bank_on_the_coordinator() {
        let banks = ling_nextn_banks(&official()).unwrap();
        assert_eq!(banks.layers().map(|(layer, _)| layer).collect::<Vec<_>>(), [72]);
        assert_eq!(banks.required().iter().map(|key| key.directory()).collect::<Vec<_>>(),
            ["fp8-ling3/rtx/tp1-w1280-once0-v1"]);
        assert_eq!(banks.layer(72).unwrap().slice.range(), 0..1280);
    }

    #[test]
    fn coverage_allows_extra_keys_but_bound_table_is_exact_and_ordered() {
        let cfg = official();
        let layers = cfg.routed_layers();
        let plan = ling_bank_recipe(&cfg, Fp8, LingHome::default(), home(6, &layers)).unwrap();
        assert!(plan.ranks(Rtx).is_empty());
        let banks = &plan.ranks(Spark)[0];
        let keys = banks.required();
        assert_eq!(keys.len(), 4);
        let mut available = keys.iter().copied().collect::<BTreeSet<_>>();
        banks.verify_coverage(&available).unwrap();
        banks.verify_bound(keys).unwrap();
        let mut wrong = keys.to_vec();
        wrong.swap(0, 1);
        assert!(banks.verify_bound(&wrong).is_err());
        assert!(banks.verify_bound(&keys[1..]).is_err());
        let slice = banks.layer(64).unwrap().slice;
        let index = banks.layer(64).unwrap().bank_index;
        assert_eq!(slice.width, 256);
        for alias in [
            LingBankKey::new(crate::families::ling3::routed::layer_slice(&cfg, 64, 5, 0).unwrap(), Spark, Fp8),
            LingBankKey::new(slice, Spark, Exl3K45Mul1),
            LingBankKey::new(slice, Rtx, Fp8),
        ] {
            available.insert(alias);
            banks.verify_coverage(&available).unwrap();
            let mut extra = keys.to_vec();
            extra.push(alias);
            assert!(banks.verify_bound(&extra).is_err());
            available.remove(&keys[index]);
            assert!(banks.verify_coverage(&available).is_err());
            available.insert(keys[index]);
            wrong = keys.to_vec();
            wrong[index] = alias;
            assert!(banks.verify_bound(&wrong).is_err());
        }
        for other in keys {
            if *other != keys[index] {
                wrong[index] = *other;
                assert!(banks.verify_bound(&wrong).is_err());
            }
        }
    }

    #[test]
    fn reject_invalid_home_world_order_and_partition() {
        let cfg = official();
        let all = cfg.routed_layers();
        let absent = LingHome::default();
        let local = home(1, &all);
        let plan = ling_bank_recipe(&cfg, Fp8, local, absent).unwrap();
        assert!(plan.ranks(Spark).is_empty());
        for (rtx, spark) in [
            (home(0, &all), absent),
            (absent, home(0, &all)),
            (home(1, &[]), local),
            (local, home(1, &[])),
            (home(3, &all), absent),
            (absent, home(9, &all)),
            (absent, absent),
            (home(1, &all[..2]), home(1, &all[1..])),
            (home(1, &all[..1]), home(1, &all[2..])),
            (home(1, &[5, 4]), home(2, &all[2..])),
            (home(1, &all[2..]), home(2, &[5, 4])),
            (home(1, &[4, 4]), home(2, &all[1..])),
            (home(1, &[3]), local),
            (local, home(1, &[cfg.mtp_layer()])),
        ] {
            assert!(ling_bank_recipe(&cfg, Fp8, rtx, spark).is_err(), "{rtx:?} {spark:?}");
        }
    }

    #[test]
    fn package_dimensions_are_fixed_but_layer_range_and_activation_follow_config() {
        let mut cfg = official();
        cfg.first_dense += 1;
        cfg.routed_limits[63] = 10.0;
        let layers = cfg.routed_layers();
        let plan = |cfg: &Ling3Config| ling_bank_recipe(cfg, Exl3K45Mul1, home(2, &layers), LingHome::default());
        let recipe = plan(&cfg).unwrap();
        let rank = &recipe.ranks(Rtx)[0];
        assert!(rank.layer(4).is_none());
        assert_eq!(rank.layer(63).unwrap().key.class(), Post10);
        for invalid in [
            Ling3Config {
                hidden: 2048,
                ..cfg.clone()
            },
            Ling3Config {
                experts: 256,
                ..cfg.clone()
            },
            Ling3Config { topk: 4, ..cfg.clone() },
            Ling3Config {
                moe_intermediate: 1024,
                ..cfg.clone()
            },
        ] {
            assert!(plan(&invalid).is_err());
        }
        cfg.routed_limits[63] = 5.0;
        assert!(plan(&cfg).is_err());
    }
}
