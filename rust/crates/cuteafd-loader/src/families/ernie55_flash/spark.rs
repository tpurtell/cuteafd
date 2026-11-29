//! ERNIE target's single BF16 latent Spark endpoint and shared owner facts.
use crate::placement::{PreparedSparkLink, SparkEndpointOwners, SparkIntakeCandidates,
    planner::{Lifetime, Refusal}};
use cuteafd_core::{ExpertGeometry, SparkEndpoint, SparkIngress, SparkRings};
use cuteafd_core::spark_reply::SparkReplyFormat;

/// The target uses BF16 ingress at every row count (E2's native EXL3 input).
/// Admission must use the largest decode or unit capacity, not the span.
pub fn link(ranks: usize, capacity: u32, waves: usize) -> Result<PreparedSparkLink, Refusal> {
    let rings = crate::plan::layout::spark_ring_geometry(1);
    PreparedSparkLink::endpoint("ernie55_flash.spark", 0,
        SparkEndpointOwners {
            ranks, geometry: ExpertGeometry::ERNIE55_FLASH,
            endpoint: SparkEndpoint { capacity, ingress: SparkIngress::Bf16,
                ring_depth: None, partial_reply_bytes: None },
            rings: SparkRings { max_frame_bytes: rings.max_frame_bytes, depth: rings.depth,
                slot_bytes: rings.slot_bytes, alignment: rings.alignment },
        },
        waves, true, true, SparkIntakeCandidates::Probed, SparkReplyFormat::Bf16, Lifetime::TARGET)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn target_transport_uses_the_latent_not_the_residual() {
        let shape = link(2, 4096, 2).unwrap().geometry();
        assert_eq!(shape.endpoints.geometry, ExpertGeometry::ERNIE55_FLASH);
        assert_eq!(shape.endpoints.endpoint.ingress, SparkIngress::Bf16);
        assert_eq!(shape.intake.row_bytes, 4096);
        assert_eq!(shape.intake.rows, 4096);
        assert_eq!(shape.intake.waves, 2);
        for world in 1..=8 {
            let recipe = crate::plan::experts::spark_recipe("ernie55f:exl3-k45-mul1", 2048, world).unwrap();
            assert!(recipe.stored_widths.iter().all(|w| w % 128 == 0));
        }
    }
}
