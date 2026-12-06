//! Versioned ownership for the HF-indexed Kimi PMUL1x routed experts.
use crate::tp_units::{RankUnits, UnitRule};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Pmul1xCodec {
    #[serde(rename = "pmul1x-f16")]
    Pmul1xF16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Pmul1xWidth {
    #[serde(rename = "k1p5")]
    K1p5,
}

impl Pmul1xWidth {
    pub const fn tile_bytes(self) -> usize {
        match self {
            Self::K1p5 => 48,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
enum SliceRole {
    #[serde(rename = "spark")]
    Spark,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
enum SliceVersion {
    #[serde(rename = "cuteafd.exlr8-slice.v1")]
    V1,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pmul1xSlice {
    schema: SliceVersion,
    role: SliceRole,
    pub codec: Pmul1xCodec,
    pub width: Pmul1xWidth,
    pub source_sha256: String,
    pub abi_version: u32,
    pub program_sha256: String,
    pub layer: u32,
    pub world: u32,
    pub rank: u32,
    pub unit_map: String,
    /// Physical 128-column units of gate, up and down owned by this rank.
    pub projection_counts: [u32; 3],
}

#[derive(Debug, thiserror::Error)]
pub enum PmulSliceError {
    #[error("PMUL1x requires canonical lowercase SHA256 source and program seals")]
    Source,
    #[error("PMUL1x rank, world or layer is outside the released Kimi geometry")]
    Geometry,
    #[error("PMUL1x source or rotated unit ownership differs from the local selection")]
    Ownership,
}

impl Pmul1xSlice {
    pub const ABI_VERSION: u32 = 1;
    pub const HIDDEN: usize = 3584;
    pub const INTERMEDIATE: usize = 3072;
    pub const EXPERTS: usize = 896;
    pub const UNIT_COLUMNS: usize = 128;
    pub const UNITS: usize = Self::INTERMEDIATE / Self::UNIT_COLUMNS;

    pub fn rank_units(
        layer: usize,
        world: usize,
        rank: usize,
    ) -> Result<RankUnits, PmulSliceError> {
        if !(1..=92).contains(&layer)
            || !(1..=crate::MAX_SPARK_WORLD).contains(&world)
            || rank >= world
        {
            return Err(PmulSliceError::Geometry);
        }
        RankUnits::new(
            UnitRule::Rotated,
            Self::EXPERTS,
            Self::INTERMEDIATE,
            Self::UNIT_COLUMNS,
            layer,
            world,
            rank,
        )
        .map_err(|_| PmulSliceError::Geometry)
    }

    pub fn for_rank(
        source: &str,
        program: &str,
        layer: usize,
        world: usize,
        rank: usize,
    ) -> Result<Self, PmulSliceError> {
        if ![source, program].iter().all(|seal| {
            seal.len() == 64
                && seal
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        }) {
            return Err(PmulSliceError::Source);
        }
        let map = Self::rank_units(layer, world, rank)?;
        let count = u32::try_from(map.resident_units()).map_err(|_| PmulSliceError::Geometry)?;
        Ok(Self {
            schema: SliceVersion::V1,
            role: SliceRole::Spark,
            codec: Pmul1xCodec::Pmul1xF16,
            width: Pmul1xWidth::K1p5,
            source_sha256: source.to_owned(),
            abi_version: Self::ABI_VERSION,
            program_sha256: program.to_owned(),
            layer: layer as u32,
            rank: rank as u32,
            world: world as u32,
            unit_map: map.fingerprint(),
            projection_counts: [count; 3],
        })
    }

    pub fn validate_for_rank(
        &self,
        source: &str,
        program: &str,
        layer: usize,
        world: usize,
        rank: usize,
    ) -> Result<(), PmulSliceError> {
        if *self != Self::for_rank(source, program, layer, world, rank)? {
            return Err(PmulSliceError::Ownership);
        }
        Ok(())
    }
}

/// The legacy variant has its original JSON representation. Each inner type
/// rejects unknown fields, including the other variant's discriminators.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum RoutedSparkSlice {
    Legacy(super::SparkSlice),
    Pmul1x(Pmul1xSlice),
}

impl From<super::SparkSlice> for RoutedSparkSlice {
    fn from(slice: super::SparkSlice) -> Self {
        Self::Legacy(slice)
    }
}

impl RoutedSparkSlice {
    pub fn layer(&self) -> u32 {
        match self {
            Self::Legacy(slice) => slice.layer,
            Self::Pmul1x(slice) => slice.layer,
        }
    }

    pub fn legacy(&self) -> Option<&super::SparkSlice> {
        match self {
            Self::Legacy(slice) => Some(slice),
            Self::Pmul1x(_) => None,
        }
    }

    pub fn legacy_mut(&mut self) -> Option<&mut super::SparkSlice> {
        match self {
            Self::Legacy(slice) => Some(slice),
            Self::Pmul1x(_) => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn typed_rank_slice_binds_codec_width_source_and_ownership() {
        let source = "a".repeat(64);
        let program = "c".repeat(64);
        let slice = Pmul1xSlice::for_rank(&source, &program, 1, 6, 5).unwrap();
        assert_eq!(slice.projection_counts, [896 * 4; 3]);
        let wire = serde_json::to_value(RoutedSparkSlice::Pmul1x(slice.clone())).unwrap();
        assert!(serde_json::from_value::<super::super::SparkSlice>(wire.clone()).is_err());
        assert_eq!(
            serde_json::from_value::<RoutedSparkSlice>(wire.clone()).unwrap(),
            RoutedSparkSlice::Pmul1x(slice.clone())
        );
        for (field, value) in [
            ("codec", "e4m3"),
            ("width", "k2"),
            ("schema", "v2"),
            ("role", "coordinator"),
        ] {
            let mut wrong = wire.clone();
            wrong[field] = value.into();
            assert!(serde_json::from_value::<RoutedSparkSlice>(wrong).is_err());
        }
        assert!(slice.validate_for_rank(&source, &program, 1, 6, 4).is_err());
        assert!(slice
            .validate_for_rank(&"b".repeat(64), &program, 1, 6, 5)
            .is_err());
        let mut corrupt = slice;
        corrupt.projection_counts[0] -= 1;
        assert!(corrupt
            .validate_for_rank(&source, &program, 1, 6, 5)
            .is_err());
    }

    #[test]
    fn legacy_slice_wire_is_unchanged() {
        let wire = serde_json::json!({"unit_map":null,"layer":7,"first":0,"width":128,
            "stored_width":128,"tiers":[2,3,4],"projection_counts":[[1,1,1],[0,0,0],[0,0,0]]});
        let slice: RoutedSparkSlice = serde_json::from_value(wire.clone()).unwrap();
        assert!(matches!(slice, RoutedSparkSlice::Legacy(_)));
        assert_eq!(serde_json::to_value(slice).unwrap(), wire);
        assert!(serde_json::from_value::<Pmul1xSlice>(wire).is_err());
    }
}
