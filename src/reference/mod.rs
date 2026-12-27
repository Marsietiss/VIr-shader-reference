//! The reference. A console compute program run on the CPU from its
//! machine code: 32 or 64 lanes a wave, EXEC, VCC, SCC, M0, MODE, group memory and memory.
//!
//! It shares [`crate::gfx10`]'s decoder with the translator and nothing else: not the IR, the
//! structurer, the resource tracking or the lowering. So a wrong answer of those shows against
//! it. (A wrong decode would not; `gfx10`'s own tests print every instruction in AMD's syntax.)
//!
//! Rules are AMD's "RDNA 2" Instruction Set Architecture (30 November 2020) and, for the
//! unfused `v_mad_f32`/`v_mac_f32` that guide no longer has, the RDNA 1 guide's "multiply, then
//! add". Where both are silent, [`Run::open`] names what the run met, so that nobody takes
//! such a result for the console's. No console is at hand: this is a model, not a capture.
//!
//! Programs of the graphics stages run too ([`run_from`]): their starting registers and
//! attributes are given, their exports and messages kept ([`stage`]).
//!
//! What it does not know it refuses by name ([`run`] gives an error): among images ([`image`]) the tilings
//! that hang on a chip's memory pipes, anisotropic filters where slopes choose the level, and compare samples of cubes.

pub mod bvh;
mod block;
mod formats;
mod image;
mod layout;
pub mod past;
mod level;
pub mod num;
mod run;
mod scalar;
mod share;
mod stage;
mod table;
mod vector;

pub use image::{Wanted, asked, compared, mistaken, unmade, wanted};
pub use run::{CODE, Dispatch, Memory, Order, Run, run, run_from};
pub use stage::{Export, Param, Start};

#[cfg(test)]
mod image_tests;
#[cfg(test)]
mod tests;
