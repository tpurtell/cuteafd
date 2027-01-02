//! Dense Qwen decode geometry. M128 is reserved for graph qualification.
//! Serving admission remains bounded by the M64 envelope.
use cuteafd_loader_plan::plan::decode_rows::DecodeRowsRequest;

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("dense Qwen decode rows {0} outside compiled envelope 1..=128")]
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
}

/// Keep the scheduler's actual row budget distinct from a rounded native
/// program and owner extent (e.g. 96 rows uses M128, not a 128-row budget).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeShape {
    rows: usize,
    capacity: DecodeCapacity,
}

impl DecodeShape {
    pub fn for_rows(rows: usize) -> Result<Self, InvalidDecodeRows> {
        Ok(Self { rows, capacity: DecodeCapacity::for_rows(rows)? })
    }

    /// Public planning still uses the shared family descriptor's 64-row limit.
    pub fn resolve_public(request: DecodeRowsRequest) -> Result<Self, cuteafd_loader_plan::plan::PlanError> {
        let rows = cuteafd_loader_plan::plan::resolve_decode_rows("qwen3_5", request)? as usize;
        Self::for_rows(rows).map_err(|error| cuteafd_loader_plan::plan::PlanError::InvalidOption {
            option: "--decode-rows", reason: error.to_string(),
        })
    }

    /// Validate the shipping M64 envelope without treating allocated slots as
    /// live lane members. Wider shapes require separate qualification.
    pub fn validate_public(self, concurrency: usize) -> anyhow::Result<()> {
        anyhow::ensure!(self.capacity == DecodeCapacity::M64 && (1..=self.rows).contains(&concurrency),
            "dense Qwen live decode budget {} must cover {concurrency} lanes within M64", self.rows);
        Ok(())
    }

    pub const fn rows(self) -> usize { self.rows }
    pub const fn capacity(self) -> DecodeCapacity { self.capacity }

    /// Future graph qualification must cover exact rows up to the actual
    /// scheduling budget, independently of the compiled native envelope.
    pub fn exact_graph_rows(self) -> std::ops::RangeInclusive<usize> { 1..=self.rows }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_cpu_decode_shape_keeps_budget_and_capacity_separate() {
        for (rows, capacity) in [(1, DecodeCapacity::M64), (16, DecodeCapacity::M64),
            (32, DecodeCapacity::M64), (64, DecodeCapacity::M64), (65, DecodeCapacity::M128),
            (96, DecodeCapacity::M128), (128, DecodeCapacity::M128)] {
            let shape = DecodeShape::for_rows(rows).unwrap();
            assert_eq!((shape.rows(), shape.capacity()), (rows, capacity));
            assert_eq!(shape.exact_graph_rows().collect::<Vec<_>>(), (1..=rows).collect::<Vec<_>>());
        }
        for rows in [0, 129, usize::MAX] {
            assert_eq!(DecodeShape::for_rows(rows), Err(InvalidDecodeRows(rows)));
        }
    }

    #[test]
    fn dense_cpu_decode_public_policy_remains_narrow() {
        for gpus in [1, 2] {
            let request = |requested, concurrency| DecodeRowsRequest {
                requested, concurrency, decode_lanes: 1, rtx_gpus: gpus, draft_length: None,
            };
            for (requested, concurrency, actual) in [(None, 16, 64), (Some(1), 1, 1),
                (Some(16), 16, 16), (Some(32), 32, 32), (Some(64), 16, 64)] {
                let shape = DecodeShape::resolve_public(request(requested, concurrency)).unwrap();
                assert_eq!((shape.rows(), shape.capacity()), (actual, DecodeCapacity::M64));
            }
            for rows in [65, 96, 128, 129] {
                assert!(matches!(DecodeShape::resolve_public(request(Some(rows), 16)),
                    Err(cuteafd_loader_plan::plan::PlanError::UnsupportedDecodeRows { value, capacity: 64, .. }) if value == rows));
            }
            assert!(DecodeShape::resolve_public(request(Some(0), 1)).is_err());
            assert!(DecodeShape::resolve_public(request(Some(1), 2)).is_err());
        }
    }
}
