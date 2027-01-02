//! Model-specific CLI execution. Shared argument parsing stays in crate::cli.

mod anima;
pub(super) use anima::run_anima;

mod moss;
pub(super) use moss::run_moss;

mod sd;
pub(super) use sd::run_sd;

mod qwen21;
pub(super) use qwen21::run_qwen21;

mod qwenimage;
pub(super) use qwenimage::run_qwen_image;

mod ming;
pub(super) use ming::run_ming;

mod flux;
pub(super) use flux::run_flux;

mod ideogram;
pub(super) use ideogram::run_ideogram;

mod h3;
pub(super) use h3::run_h3;

mod nemotron;
pub(super) use nemotron::run_nemotron;

mod beers;
pub(super) use beers::run_beers;
mod dreamlite2;
pub(super) use dreamlite2::run_dreamlite2;

mod wegen2;
pub(super) use wegen2::run_wegen2;

mod magi2;
pub(super) use magi2::run_magi2;

mod ltx;
pub(super) use ltx::run_ltx;

mod text;
pub(super) use text::run_generate_text;
pub(super) use text::run_tipo;

mod tools;
pub(super) use tools::run_remove_background;
pub(super) use tools::run_super_res;
pub(super) use tools::run_pixal3d;
pub(super) use tools::run_triposplat;

mod krea;
pub(super) use krea::run_krea;
