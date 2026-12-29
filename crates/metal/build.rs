//! AOT-compiles Chime's product-specific Metal compute kernels (`snlm_gather_q8`,
//! `concat_pair_f16`) via `tensa-metal-build` (`clade:DES-509`).
//!
//! All generic quantized, attention, `LoRA`, argmax+LSE, and audio-encoder inference kernels are
//! provided directly by `tensa-ops` (`features = ["infer-f16", "infer-audio"]`).
#![allow(clippy::expect_used, clippy::panic)]

use tensa_metal_build::{MetalBuildConfig, ShaderTiers, compile_shaders};

fn main() {
    let cfg = MetalBuildConfig::new("chime_custom", ShaderTiers::Metal3And4)
        .const_name("CHIME_CUSTOM_METALLIB");
    compile_shaders(&cfg).unwrap_or_else(|e| {
        panic!("failed to compile chime_custom Metal shaders: {e}");
    });
}
