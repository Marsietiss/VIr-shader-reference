//! A reference for RDNA 2 shader machine code: [`reference`] runs a program on the CPU, [`gfx10`]
//! decodes it, [`cases`] compares the model with what a real chip wrote.

pub mod cases;
pub mod gfx10;
pub mod reference;

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum ShaderError {
    #[error("GFX10 code at {offset:#x}: {reason}")]
    Isa { offset: usize, reason: &'static str },
    #[error("GFX10 code at {offset:#x}: {what} is not supported")]
    Unsupported { offset: usize, what: &'static str },
}
