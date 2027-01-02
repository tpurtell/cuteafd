//! Layer 3: thin multi-family coordinator and registry assembly crate.
//!
//! Single-family, planning, placement, and checkpoint-I/O callers import their
//! owning crates directly (`cuteafd-loader-io`, `cuteafd-loader-placement`,
//! `cuteafd-loader-plan`, `cuteafd-loader-<family>`). This crate exposes only
//! genuine multi-family dispatch (`read_expert_catalog`, `plan::*`).

pub mod expert_catalog_dispatch;
pub mod plan;

pub use expert_catalog_dispatch::{read_expert_catalog, read_expert_catalog_view};

#[cfg(test)]
mod tests;

#[cfg(test)]
mod placement {
    use cuteafd_loader_placement::placement::*;
    mod tests;
    mod graph_reserve_coverage_tests;
    mod inventory {
        mod tests {
            use cuteafd_loader_placement::placement::inventory::*;
            use serde_json::json;
            include!("moved_placement_tests/placement_inventory_tests.rs");
        }
        mod spark_inventory {
            mod tests {
                use cuteafd_loader_placement::placement::inventory::spark_inventory::*;
                use serde_json::json;
                include!("moved_placement_tests/placement_spark_inventory_tests.rs");
            }
        }
    }
    mod planner {
        mod tests {
            use cuteafd_loader_placement::placement::planner::*;
            include!("moved_placement_tests/placement_planner_tests.rs");
        }
    }
    mod spark {
        mod tests {
            use cuteafd_loader_placement::placement::spark::*;
            include!("moved_placement_tests/placement_spark_tests.rs");
        }
    }
    mod graph_nodes {
        use cuteafd_loader_placement::placement::graph_nodes::*;
        include!("moved_placement_tests/graph_nodes_tests.rs");
    }
}

#[cfg(test)]
mod serving_capacity {
    mod multi_family_tests;
    mod prefill_waves {
        mod tests {
            use cuteafd_loader_placement::serving_capacity::prefill_waves::*;
            include!("moved_placement_tests/prefill_waves_tests.rs");
        }
    }
    mod spark_memory {
        mod tests {
            use cuteafd_loader_placement::serving_capacity::spark_memory::*;
            include!("moved_placement_tests/spark_memory_tests.rs");
        }
    }
    mod weight_storage {
        mod tests {
            use anyhow::Result;
            use cuteafd_loader_placement::serving_capacity::weight_storage::*;
            include!("moved_placement_tests/weight_storage_tests.rs");
        }
    }
}

#[cfg(test)]
mod formats {
    mod block_dspark {
        mod tests {
            include!("moved_plan_tests/formats_block_dspark_tests.rs");
        }
    }
    mod dflash {
        mod tests {
            include!("moved_plan_tests/formats_dflash_tests.rs");
        }
    }
}

#[cfg(test)]
mod families {
    mod deepseek_v41 {
        mod v41_exl3 {
            mod tests {
                include!("moved_placement_tests/v41_exl3_tests.rs");
            }
        }
        mod v41_exl3_residency {
            mod tests {
                use cuteafd_loader_placement::families::deepseek_v41::v41_exl3_residency::*;
                include!("moved_placement_tests/v41_exl3_residency_tests.rs");
            }
        }
    }
}

#[cfg(test)]
mod push_load {
    mod builder {
        mod tests {
            use cuteafd_loader_placement::push_load::builder::*;
            include!("moved_placement_tests/push_load_builder_tests.rs");
        }
        mod coordinator_tests {
            use cuteafd_loader_placement::push_load::builder::*;
            use cuteafd_loader_placement::push_load::builder::test_helpers as tests;
            include!("moved_placement_tests/push_load_coordinator_tests.rs");
        }
    }
}
