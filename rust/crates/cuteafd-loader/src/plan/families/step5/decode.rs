//! Step-5 verify scheduling and compiled decode owner extents.
//! The M128 envelope is CPU preparation, not serving admission: STEP5 still
//! declares a public max of 64, independently of these geometry facts.
use crate::plan::decode_rows::DecodeRowsRequest;

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("Step-5 decode rows {0} outside compiled envelope 1..=128")]
pub struct InvalidDecodeRows(pub usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeCapacity {
    M64,
    M128,
}

impl DecodeCapacity {
    pub fn for_rows(rows: usize) -> Result<Self, InvalidDecodeRows> {
        match rows {
            1..=64 => Ok(Self::M64),
            65..=128 => Ok(Self::M128),
            _ => Err(InvalidDecodeRows(rows)),
        }
    }

    pub const fn rows(self) -> usize {
        match self { Self::M64 => 64, Self::M128 => 128 }
    }

    pub const fn suffix(self) -> &'static str {
        match self { Self::M64 => "_m64", Self::M128 => "_m128" }
    }

    /// Neither the serving ladder nor the qualified M64 traces authorize
    /// bucketing an M128 program. This is a boot capacity decision.
    pub const fn qualified_buckets(self) -> bool { matches!(self, Self::M64) }

    /// Preserve the existing smaller-span M64 owner, but require an M128
    /// compute workspace to contain the entire compiled width even if the
    /// prefill unit is narrower. No per-wave allocation is implied.
    pub const fn owner_rows(self, span: usize) -> usize {
        let rows = self.rows();
        if matches!(self, Self::M128) || span >= rows { rows } else { span }
    }

    pub const fn workspace_rows(self, span: usize) -> usize {
        let rows = self.owner_rows(span);
        if span > rows { span } else { rows }
    }

    /// Exact-row wide startup census, never a reused M64 trace.
    pub fn wide_exact_rows(self) -> Option<std::ops::RangeInclusive<usize>> {
        match self { Self::M64 => None, Self::M128 => Some(1..=self.rows()) }
    }
}

/// Keep the scheduler's actual requested row budget distinct from a rounded
/// program and allocation envelope (e.g. 96 rows uses M128, not a 128 budget).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeShape {
    rows: usize,
    capacity: DecodeCapacity,
}

impl DecodeShape {
    pub fn for_rows(rows: usize) -> Result<Self, InvalidDecodeRows> {
        Ok(Self { rows, capacity: DecodeCapacity::for_rows(rows)? })
    }

    pub fn resolve_public(request: DecodeRowsRequest) -> Result<Self, crate::plan::PlanError> {
        let rows = crate::plan::resolve_decode_rows("step5", request)? as usize;
        // Public family support is deliberately narrower than this type.
        Self::for_rows(rows).map_err(|error| crate::plan::PlanError::InvalidOption {
            option: "--decode-rows", reason: error.to_string(),
        })
    }

    /// Public startup and offline admission agree: no row-budget clamp and
    /// no wide-capacity activation. A smaller budget never shrinks the input span.
    pub fn validate_public_extent(self, sequences: usize, unit_rows: usize) -> anyhow::Result<()> {
        anyhow::ensure!(self.capacity == DecodeCapacity::M64 && sequences > 0
            && sequences <= self.rows && self.rows <= unit_rows,
            "Step-5 verify-row budget {} outside public capacity or lane extent ({sequences} sequences, {unit_rows} unit rows)",
            self.rows);
        Ok(())
    }

    pub const fn rows(self) -> usize { self.rows }
    pub const fn capacity(self) -> DecodeCapacity { self.capacity }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn step5_cpu_decode_shape_preserves_budget_and_compiled_capacity() {
        for (rows, capacity) in [(1, DecodeCapacity::M64), (16, DecodeCapacity::M64),
            (64, DecodeCapacity::M64), (65, DecodeCapacity::M128),
            (96, DecodeCapacity::M128), (128, DecodeCapacity::M128)] {
            let shape = DecodeShape::for_rows(rows).unwrap();
            assert_eq!((shape.rows(), shape.capacity()), (rows, capacity));
        }
        for rows in [0, 129, usize::MAX] {
            assert_eq!(DecodeShape::for_rows(rows), Err(InvalidDecodeRows(rows)));
        }
        assert_eq!(DecodeCapacity::M64.suffix(), "_m64");
        assert_eq!(DecodeCapacity::M128.suffix(), "_m128");
        assert!(DecodeCapacity::M64.qualified_buckets());
        assert!(!DecodeCapacity::M128.qualified_buckets());
        assert_eq!(DecodeCapacity::M64.owner_rows(4096), 64);
        assert_eq!(DecodeCapacity::M64.owner_rows(32), 32);
        assert_eq!(DecodeCapacity::M128.owner_rows(64), 128);
        assert_eq!(DecodeCapacity::M128.workspace_rows(64), 128);
        assert_eq!(DecodeCapacity::M128.workspace_rows(4096), 4096);
        assert_eq!(DecodeCapacity::M128.wide_exact_rows().unwrap().count(), 128);
        assert!(DecodeCapacity::M64.wide_exact_rows().is_none());
    }

    #[test]
    fn step5_cpu_decode_public_policy_keeps_cap_64() {
        for gpus in [1, 2] {
            let request = |requested| DecodeRowsRequest {
                requested, concurrency: 16, decode_lanes: 1, rtx_gpus: gpus, draft_length: None,
            };
            for requested in [None, Some(16), Some(64)] {
                let shape = DecodeShape::resolve_public(request(requested)).unwrap();
                assert_eq!(shape.rows(), requested.unwrap_or(64) as usize);
                assert_eq!(shape.capacity(), DecodeCapacity::M64);
            }
            for value in [0, 65, 96, 128, 129] {
                assert!(DecodeShape::resolve_public(request(Some(value))).is_err());
            }
        }
    }
}
