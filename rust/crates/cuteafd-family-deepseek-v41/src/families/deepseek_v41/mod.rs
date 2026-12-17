//! DeepSeek V4.1 (module names keep their `v41_` prefix).

pub mod v41_attention_binding;
pub mod v41_attention_output;
pub mod v41_attention_query;
pub mod v41_backbone_cache;
pub mod v41_backbone_execution;
pub mod v41_backbone_hc;
pub mod v41_backbone_lane;
pub mod v41_backbone_router;
pub mod v41_backbone_shared;
pub mod v41_block;
pub mod v41_cli;
pub mod v41_compressor;
pub mod v41_dspark_cache;
pub mod v41_engram;
pub mod v41_experts;
pub mod v41_hc;
pub mod v41_index_lane;
pub mod v41_index_query;
pub mod v41_index_selection;
pub mod v41_live_rows;
pub mod graph_policy;
pub mod v41_native_serve;
pub mod v41_golden;
pub mod v41_projection_tp2;
pub mod v41_requests;
pub mod v41_shared_ffn;
pub mod v41_sparse_attention;
pub mod v41_target_embedding;
pub mod v41_target_head;
pub mod v41_target_pass;
pub mod v41_tensors;
pub mod v41_core_matrix;
pub mod v41_trellis_core;
mod weight_layout;
pub mod v41_vision;
pub mod v41_vision_encoder;
pub mod v41_window;
#[cfg(test)]
#[path = "coordinator_golden_tests.rs"]
mod coordinator_golden_tests;
#[cfg(test)]
mod scale_code_golden_tests;
