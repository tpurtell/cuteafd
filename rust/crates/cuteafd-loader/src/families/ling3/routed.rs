//! Exact layer-local routed slices and immutable package identities. This is
//! a planning contract, not registry or installed-package authorization.
use super::Ling3Config;
use anyhow::{ensure, Context, Result};
use cuteafd_core::{FfnActivation, tp_units::LayerShard};
use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub enum LingRoutedClass {
    #[serde(rename = "once0-v1")] Once0,
    #[serde(rename = "post10-v1")] Post10,
}
impl LingRoutedClass {
    pub fn tag(self) -> &'static str {
        match self { Self::Once0 => "once0-v1", Self::Post10 => "post10-v1" }
    }

    pub fn from_tag(tag: &str) -> Result<Self> {
        match tag {
            "once0-v1" => Ok(Self::Once0),
            "post10-v1" => Ok(Self::Post10),
            _ => anyhow::bail!("unknown Ling routed class {tag:?}"),
        }
    }

    /// The class-keyed routed geometry Ling native validation takes explicitly.
    pub fn expert_geometry(self) -> cuteafd_core::ExpertGeometry {
        cuteafd_core::ExpertGeometry::ling3(self.tag()).expect("Ling class tags are valid geometry keys")
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub struct LingLayerSlice {
    pub layer: usize,
    pub world: usize,
    pub rank: usize,
    pub first: usize,
    pub width: usize,
    pub class: LingRoutedClass,
}

impl LingLayerSlice {
    /// Target layers only: the local native FP8 NextN owner is independent.
    pub fn new(cfg: &Ling3Config, layer: usize, world: usize, rank: usize) -> Result<Self> {
        ensure!((1..=8).contains(&world) && cfg.is_moe(layer) && layer < cfg.layers,
            "Ling target shard requires routed layer and transport TP1..8");
        let class = match cfg.activation(layer, false, false).context("missing Ling routed activation")? {
            FfnActivation::SiluFp32Once => LingRoutedClass::Once0,
            FfnActivation::SiluPostClampFp32Product { limit: 10.0 } => LingRoutedClass::Post10,
            _ => anyhow::bail!("unsupported Ling routed activation"),
        };
        let shard = LayerShard::new(cfg.moe_intermediate, super::weights::BLOCK, layer, world, rank)?;
        Ok(Self { layer, world, rank, first: shard.first, width: shard.width, class })
    }

    /// The NextN layer whole on the coordinator: its experts are FP8 whatever the backbone's format.
    pub fn nextn(cfg: &Ling3Config) -> Result<Self> {
        ensure!(matches!(cfg.activation(cfg.mtp_layer(), false, true), Some(FfnActivation::SiluFp32Once)),
            "unsupported Ling NextN routed activation");
        Ok(Self { layer: cfg.mtp_layer(), world: 1, rank: 0, first: 0, width: cfg.moe_intermediate,
            class: LingRoutedClass::Once0 })
    }

    pub fn range(self) -> std::ops::Range<usize> { self.first..self.first + self.width }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub enum LingRoutedFormat { Exl3K45Mul1, Fp8 }

impl LingRoutedFormat {
    pub fn tag(self) -> &'static str {
        match self { Self::Exl3K45Mul1 => "exl3-k45-mul1", Self::Fp8 => "fp8" }
    }

    pub fn from_tag(tag: &str) -> Result<Self> {
        match tag {
            "exl3-k45-mul1" => Ok(Self::Exl3K45Mul1),
            "fp8" => Ok(Self::Fp8),
            _ => anyhow::bail!("unknown Ling routed format {tag:?}"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub enum LingRoutedRole { Spark, Rtx }

impl LingRoutedRole {
    pub fn tag(self) -> &'static str {
        match self { Self::Spark => "spark", Self::Rtx => "rtx" }
    }

    pub fn from_tag(tag: &str) -> Result<Self> {
        match tag {
            "spark" => Ok(Self::Spark),
            "rtx" => Ok(Self::Rtx),
            _ => anyhow::bail!("unknown Ling routed role {tag:?}"),
        }
    }
}

/// Role is part of the binding (wire inputs and native code can differ).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub struct LingBankKey {
    role: LingRoutedRole,
    format: LingRoutedFormat,
    world: usize,
    width: usize,
    class: LingRoutedClass,
}

impl LingBankKey {
    pub fn new(slice: LingLayerSlice, role: LingRoutedRole, format: LingRoutedFormat) -> Self {
        Self { role, format, world: slice.world, width: slice.width, class: slice.class }
    }

    /// A key named by a package manifest: transport TP1..8 (RTX TP1..2) and one
    /// of that world's two whole-H128 shard widths of the 1280 intermediate.
    pub fn from_parts(role: LingRoutedRole, format: LingRoutedFormat, world: usize, width: usize,
        class: LingRoutedClass) -> Result<Self> {
        ensure!((1..=8).contains(&world) && (role != LingRoutedRole::Rtx || world <= 2)
            && [10 / world * 128, 10usize.div_ceil(world) * 128].contains(&width),
            "invalid Ling package world/width {role:?} tp{world} w{width}");
        Ok(Self { role, format, world, width, class })
    }

    pub fn role(self) -> LingRoutedRole { self.role }
    pub fn format(self) -> LingRoutedFormat { self.format }
    pub fn world(self) -> usize { self.world }
    pub fn width(self) -> usize { self.width }
    pub fn class(self) -> LingRoutedClass { self.class }

    /// World-qualified logical path; physical binary dedup requires later
    /// receipt/hash verification, never width alone.
    pub fn directory(self) -> String {
        let root = match self.format {
            LingRoutedFormat::Exl3K45Mul1 => "exl3-ling3-k45-mul1",
            LingRoutedFormat::Fp8 => "fp8-ling3",
        };
        format!("{root}/{}/tp{}-w{}-{}", self.role.tag(), self.world, self.width, self.class.tag())
    }

    /// The decode program directory. Spark prefill programs are siblings of m80.
    pub fn artifact_directory(self) -> String {
        match self.format {
            LingRoutedFormat::Exl3K45Mul1 => format!("{}/m80", self.directory()),
            LingRoutedFormat::Fp8 => self.directory(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn official_layers_partition_every_world_and_class() {
        let cfg = Ling3Config::from_hf(&serde_json::from_str(include_str!("fixtures/config.json")).unwrap()).unwrap();
        let mut keys = std::collections::BTreeSet::new();
        for world in 1..=8 {
            for layer in cfg.first_dense..cfg.layers {
                let mut slices = (0..world).map(|rank| LingLayerSlice::new(&cfg, layer, world, rank).unwrap())
                    .collect::<Vec<_>>();
                slices.sort_by_key(|s| s.first);
                assert_eq!(slices.iter().flat_map(|s| s.range()).collect::<Vec<_>>(),
                    (0..cfg.moe_intermediate).collect::<Vec<_>>());
                for s in slices {
                    assert_eq!(s.class, if layer >= 64 { LingRoutedClass::Post10 } else { LingRoutedClass::Once0 });
                    keys.insert(LingBankKey::new(s, LingRoutedRole::Spark, LingRoutedFormat::Exl3K45Mul1));
                }
            }
        }
        assert_eq!(keys.len(), 26); // world-qualified aliases
        assert_eq!(keys.iter().map(|k| (k.width, k.class)).collect::<std::collections::BTreeSet<_>>().len(), 12);
        assert_eq!(keys.iter().map(|k| k.directory()).collect::<std::collections::BTreeSet<_>>().len(), keys.len());
        // Same width and class across two worlds must remain distinct keys/paths.
        let slice = (0..6).map(|rank| LingLayerSlice::new(&cfg, 64, 6, rank).unwrap())
            .find(|slice| slice.width == 256).unwrap();
        let tp5 = LingLayerSlice::new(&cfg, 64, 5, 0).unwrap();
        let a = LingBankKey::new(slice, LingRoutedRole::Spark, LingRoutedFormat::Exl3K45Mul1);
        let b = LingBankKey::new(tp5, LingRoutedRole::Spark, LingRoutedFormat::Exl3K45Mul1);
        assert_ne!(a, b);
        assert_ne!(a.directory(), b.directory());
        assert!(a.directory().contains("/tp6-w256-post10-v1"));
        assert!(b.directory().contains("/tp5-w256-post10-v1"));
        assert_eq!(keys.iter().map(|k| k.width).collect::<std::collections::BTreeSet<_>>(),
            [128, 256, 384, 512, 640, 1280].into_iter().collect());
        assert!(LingLayerSlice::new(&cfg, 3, 1, 0).is_err());
        assert!(LingLayerSlice::new(&cfg, cfg.layers, 1, 0).is_err());
        assert!(LingLayerSlice::new(&cfg, 4, 10, 0).is_err());
    }
}
