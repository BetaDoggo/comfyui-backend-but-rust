//! Host algorithms and their original golden tests without the CUDA build script.
#![cfg(test)]

extern crate self as diffusion;
#[path = "../../src/calibration/policy.rs"]
mod calibration_policy;
#[path = "../../src/cuda/transfer.rs"]
mod transfer;
#[path = "../../src/offload/planning.rs"]
mod planning;
#[path = "../../src/comfy_memory/budget.rs"]
mod budget;
#[path = "../../src/pipeline/limits.rs"]
mod limits;
#[path = "../../src/latent_ops.rs"]
pub mod latent_ops;
#[path = "../../src/samplers.rs"]
pub mod samplers;
#[allow(dead_code)]
#[path = "../../src/sampling.rs"]
pub mod sampling;

#[path = "../../swarm backend/crates/native-engine/src/noise.rs"]
mod noise;

#[path = "../samplers_match_comfy.rs"]
mod samplers_match_comfy;
#[path = "../cfg_tweaks_match_comfy.rs"]
mod cfg_tweaks_match_comfy;
#[path = "../partial_sampling_match_comfy.rs"]
mod partial_sampling_match_comfy;
#[path = "../latent_ops_match_comfy.rs"]
mod latent_ops_match_comfy;

// Parser tests use ordinary mappings only. Any attempt to pin memory on this target is a test failure.
#[allow(dead_code)]
mod cuda {
    pub fn device_sync() -> anyhow::Result<()> { unreachable!("CUDA sync in host-only test") }
    pub fn host_unregister(_: *const u8) { unreachable!("CUDA unpin in host-only test") }
    pub fn host_register(_: *const u8, _: usize, _: bool) -> Result<(), i32> { unreachable!("CUDA pin in host-only test") }
    pub fn pinned_remaining() -> Option<usize> { unreachable!("CUDA pin budget in host-only test") }
}

#[allow(dead_code)]
#[path = "../../src/st.rs"]
mod st;

#[path = "../../swarm backend/crates/native-engine/src/detect/header.rs"]
mod header;

#[path = "../../src/lora/state.rs"]
mod lora;

#[path = "../../src/tokenizer.rs"]
pub mod tokenizer;
#[path = "../../src/pipeline/tokens.rs"]
mod pipeline;
#[path = "../swarm_prompts_match.rs"]
mod swarm_prompts_match;

#[allow(dead_code)]
#[path = "../../src/pipeline/input.rs"]
mod input;
use input::{Prompt, Reference};
#[path = "../../src/pipeline/anima/cache.rs"]
mod anima_cache;

#[path = "../../src/families.rs"]
pub mod families;
#[allow(dead_code)]
#[path = "../../src/h3/shape.rs"]
mod h3_shape;
#[path = "../../src/h3/sparse.rs"]
mod h3_sparse;
pub mod h3 {
    pub use crate::h3_shape::*;
    pub use crate::h3_sparse::*;
}
#[path = "../../src/h3window.rs"]
pub mod h3window;
#[allow(dead_code)]
#[path = "../../src/cli/mod.rs"]
mod cli;

#[test]
fn h3_video_layout_matches_the_server() {
    use swarm_engine_api::minimax_h3;
    // One and two frames are special still-image layouts in the server.
    for length in 3..=3600 {
        let (frames, t, audio_t) = minimax_h3::try_temporal_shape(length).unwrap();
        let aligned = h3::align_frames(length as usize);
        let shape = h3::Shape::new(512, 512, aligned);
        assert_eq!((frames as usize, t as usize, audio_t as usize), (aligned, shape.t, shape.audio_t), "length {length}");
    }
}
