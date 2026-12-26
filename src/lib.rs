//! RDNA 2 (GFX10.3) shader machine code on the CPU: [`gfx10`] decodes it, [`reference`] runs it.
//! Start with [`reference::run`] (compute) and [`reference::run_from`] (graphics stages).

pub mod cases;
pub mod gfx10;
pub mod reference;

/// What is wrong with a program's code.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShaderError {
    Malformed(&'static str),
    Isa { offset: usize, reason: &'static str },
    Unsupported { offset: usize, what: &'static str },
}

impl std::fmt::Display for ShaderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Malformed(why) => write!(f, "malformed shader: {why}"),
            Self::Isa { offset, reason } => write!(f, "GFX10 code at {offset:#x}: {reason}"),
            Self::Unsupported { offset, what } => write!(f, "GFX10 code at {offset:#x}: {what} is not supported"),
        }
    }
}

impl std::error::Error for ShaderError {}
