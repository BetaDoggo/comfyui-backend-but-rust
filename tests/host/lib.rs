//! Host algorithms and their original golden tests without the CUDA build script.
#![cfg(test)]

extern crate self as diffusion;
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
#[path = "../../src/cli/mod.rs"]
mod cli;
