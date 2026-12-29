//! `strath` — AI-native pure Rust GPU hydraulic erosion terrain & open-world generator.

#![forbid(unsafe_code)]

pub mod biome;
pub mod dsl;
pub mod erosion;
pub mod eval;
pub mod field;
pub mod gpu;
pub mod hydrology;
pub mod io;
pub mod json;
pub mod level;
pub mod mask;
pub mod mcp;
pub mod noise;
pub mod parallel;
pub mod render;
pub mod tectonics;
pub mod tiling;
pub mod volumetric;
pub mod wasm_api;

pub use dsl::{StrathError, format_pipeline_dsl, ir_json_to_pipeline, pipeline_to_ir_json};
