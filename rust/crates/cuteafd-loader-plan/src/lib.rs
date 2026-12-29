//! Layer 1C: family-agnostic planning engine, trait contracts, layout core,
//! and draft/encoder planning.
pub mod draft_physical;
pub mod draft_physical_layout;
pub mod draft_representation;
pub mod formats;
pub mod placement;
pub mod plan;
pub mod serving_capacity;

#[cfg(test)]
mod media {
    mod pcm_audio {
        mod tests {
            include!("media_pcm_audio_tests.rs");
        }
    }
}
